def build_trainer(config):
    from .trainer_t2v import Trainer
    return Trainer(config)
