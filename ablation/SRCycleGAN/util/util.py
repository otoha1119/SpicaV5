"""This module contains simple helper functions

[SpicaV5] 上流の util/util.py から mkdirs / mkdir だけを残した（tensor2im / save_image などの 8bit RGB 用の関数は使わない。CT の読み書きは util/ct_io.py）。
"""
import os


def mkdirs(paths):
    """create empty directories if they don't exist

    Parameters:
        paths (str list) -- a list of directory paths
    """
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)


def mkdir(path):
    """create a single empty directory if it didn't exist

    Parameters:
        path (str) -- a single directory path
    """
    if not os.path.exists(path):
        os.makedirs(path)
