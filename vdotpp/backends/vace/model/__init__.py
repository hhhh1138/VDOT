def build_model(config, device):
    from .otd_vace import OTDModelVACE
    return OTDModelVACE(config, device)
