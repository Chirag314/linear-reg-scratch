import logging, os
from logging.handlers import RotatingFileHandler

def get_logger(name: str = "ml_scratch", log_dir: str = "logs", level: int = logging.INFO) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler(); ch.setLevel(level); ch.setFormatter(fmt); logger.addHandler(ch)
    fh = RotatingFileHandler(os.path.join(log_dir, "run.log"), maxBytes=5_000_000, backupCount=3)
    fh.setLevel(level); fh.setFormatter(fmt); logger.addHandler(fh)
    return logger
