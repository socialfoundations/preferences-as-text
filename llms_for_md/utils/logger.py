import logging
from pathlib import Path


def setup_log_file(
    logger_name: str,
    file_path: str | Path,
    console_level: int = logging.WARNING,
    file_level: int = logging.INFO,
) -> None:
    """Add a file handler at `file_level` and a console handler at `console_level` to the logger `logger_name`
    (None: the root logger), creating the file's folder."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(min(file_level, console_level))
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    for handler, level in ((logging.FileHandler(file_path), file_level), (logging.StreamHandler(), console_level)):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
