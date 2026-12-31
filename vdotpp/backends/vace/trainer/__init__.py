def build_trainer(config):
    from .trainer_vace import Trainer
    return Trainer(config)
