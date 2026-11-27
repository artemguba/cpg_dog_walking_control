"""Small explicit compatibility bridge for author Lab 2.1 and target Lab 3."""


def as_torch(value):
    """Return a shared Torch view of Tensor, ProxyArray or raw Warp data."""
    import torch

    if isinstance(value, torch.Tensor):
        return value
    view = getattr(value, "torch", None)
    if isinstance(view, torch.Tensor):
        return view
    raw = getattr(value, "warp", value)
    if isinstance(raw, torch.Tensor):
        return raw
    try:
        import warp as wp
    except ModuleNotFoundError:
        wp = None
    if wp is not None and isinstance(raw, wp.array):
        view = wp.to_torch(raw)
        if isinstance(view, torch.Tensor):
            return view
    # Also handle a runtime whose wp.to_torch compatibility shim returns a
    # Warp object. DLPack shares the original allocation rather than copying.
    if hasattr(raw, "__dlpack__"):
        view = torch.utils.dlpack.from_dlpack(raw)
        if isinstance(view, torch.Tensor):
            return view
    raise TypeError(f"Expected shared Torch/Warp data, got {type(value).__module__}.{type(value).__name__}")


def repair_sensor_reset_views(scene):
    """Repair only invalid cached Torch views on this environment's sensors.

    Lab's sensor reset writes True through _reset_mask_torch and passes the
    underlying _reset_mask to Warp. They must alias the same boolean buffer.
    """
    import torch

    repaired = []
    for name, sensor in scene.sensors.items():
        mask = getattr(sensor, "_reset_mask", None)
        if mask is None:
            continue  # Older Lab, or a sensor that has not initialized yet.
        cached = getattr(sensor, "_reset_mask_torch", None)
        raw = getattr(mask, "warp", mask)
        pointer = getattr(raw, "ptr", None)
        if isinstance(cached, torch.Tensor) and (pointer is None or cached.data_ptr() == pointer):
            continue
        view = as_torch(mask)
        # Older DLPack producers may export a boolean allocation as uint8.
        if view.dtype == torch.uint8:
            view = view.view(torch.bool)
        if view.dtype != torch.bool or view.ndim != 1:
            raise TypeError(f"Sensor {name}: reset mask must be a one-dimensional boolean buffer")
        if pointer is not None and view.data_ptr() != pointer:
            raise RuntimeError(f"Sensor {name}: reset mask conversion unexpectedly copied memory")
        sensor._reset_mask_torch = view
        if not isinstance(sensor._reset_mask_torch, torch.Tensor):
            raise TypeError(f"Sensor {name}: assigning the Torch reset view did not retain its type")
        repaired.append(name)
    return repaired


def yaw_ray_kwargs(ray_caster_cfg_type):
    fields=getattr(ray_caster_cfg_type,'__dataclass_fields__',{})
    if 'ray_alignment' in fields:
        return {'ray_alignment':'yaw'}
    if 'attach_yaw_only' in fields:
        return {'attach_yaw_only':True}
    raise RuntimeError('Unsupported RayCasterCfg: no recognized yaw alignment field')
