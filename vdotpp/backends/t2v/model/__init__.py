def build_model(config, device):
    from .otd_t2v import OTDModel
    return OTDModel(config, device)
