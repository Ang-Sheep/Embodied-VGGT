from os import PathLike
from os.path import abspath, dirname, expanduser, isabs, isfile, join
from pathlib import Path
import sysconfig


def get_release_root() -> str:
    return dirname(dirname(dirname(abspath(__file__))))


def get_config_root() -> str:
    source = join(get_release_root(), "configs")
    if isfile(join(source, "embodied.yaml")):
        return source
    return join(sysconfig.get_path("data"), "share", "embodied-vggt", "configs")


def get_data_root() -> str:
    return join(get_release_root(), "data")


def get_result_root() -> str:
    return join(get_data_root(), "result")


def get_custom_result_root() -> str:
    return join(get_result_root(), "custom")


def get_default_output_dir(name: str = "run") -> str:
    return join(get_custom_result_root(), name)


def resolve_release_path(path_like: str | PathLike[str]) -> str:
    path = expanduser(str(path_like))
    if isabs(path):
        return abspath(path)
    parts = Path(path).parts
    if parts and parts[0] == "configs":
        return abspath(join(get_config_root(), *parts[1:]))
    return abspath(join(get_release_root(), path))


def check_file_exist(filename, msg_tmpl: str = 'file "{}" does not exist') -> None:
    if not isfile(filename):
        raise FileNotFoundError(msg_tmpl.format(filename))
