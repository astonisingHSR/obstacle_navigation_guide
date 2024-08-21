#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：obstacle_navigation_guide
@File    ：utils.py
@IDE     ：PyCharm
@Author  ：HongShaoRou
@Date    ：2024/8/21 下午2:42
"""

import numpy as np
from numpy import float32


def scale_to_range(data, min_val, max_val):
    """
    Scales input data to the range of [-1, 1] based on provided minimum and maximum values.

    Parameters:
    data (int, float, list, numpy.ndarray): The data to scale.
    min_val (int, float): The minimum value in the original range of the data.
    max_val (int, float): The maximum value in the original range of the data.

    Returns:
    scaled_data: Data scaled to [-1, 1], type depends on input (float for single value, list or numpy.ndarray for collections).
    """
    # Convert input data to numpy array for convenience
    if isinstance(data, (int, float, float32)):
        data_array = np.array([data], dtype=float)
    elif isinstance(data, list):
        data_array = np.array(data, dtype=float)
    elif isinstance(data, np.ndarray):
        if not np.issubdtype(data.dtype, np.number):
            raise ValueError("numpy array must contain numeric data.")
        data_array = data.astype(float)
    else:
        raise ValueError("Unsupported data type. Please use int, float, list, or numpy.ndarray.")

    # Ensure min_val < max_val
    if isinstance(min_val, (int, float)):
        min_val = np.array([min_val] * len(data_array), dtype=float).reshape(data_array.shape)
    elif isinstance(min_val, list):
        min_val = np.array(min_val, dtype=float).reshape(data_array.shape)
    elif isinstance(min_val, np.ndarray):
        if not np.issubdtype(min_val.dtype, np.number):
            raise ValueError("numpy array must contain numeric data.")
    else:
        raise ValueError("Unsupported data type. Please use int, float, list, or numpy.ndarray.")

    if isinstance(max_val, (int, float)):
        max_val = np.array([max_val] * len(data_array), dtype=float).reshape(data_array.shape)
    elif isinstance(max_val, list):
        max_val = np.array(max_val, dtype=float).reshape(data_array.shape)
    elif isinstance(max_val, np.ndarray):
        if not np.issubdtype(max_val.dtype, np.number):
            raise ValueError("numpy array must contain numeric data.")
    else:
        raise ValueError("Unsupported data type. Please use int, float, list, or numpy.ndarray.")

    if (min_val >= max_val).any():
        raise ValueError("min_val must be less than max_val.")

    # Scale data to [-1, 1]
    scaled_data = (-1 + 2 * (data_array - min_val) / (max_val - min_val)).astype(np.float32)

    # Convert back to the original input type if necessary
    if isinstance(data, (int, float)):
        return scaled_data[0]
    elif isinstance(data, list):
        return scaled_data.tolist()
    return scaled_data


def unscale_from_range(scaled_data, min_val, max_val):
    """
    Unscale data from the range of [-1, 1] back to its original range based on provided minimum and maximum values.

    Parameters:
    scaled_data (int, float, list, numpy.ndarray): The data to unscale, assumed to be in the range of [-1, 1].
    min_val (int, float): The minimum value in the original range of the data.
    max_val (int, float): The maximum value in the original range of the data.

    Returns:
    original_data: Data unscaled back to its original range, type depends on input (float for single value, list or numpy.ndarray for collections).
    """
    # Convert input scaled_data to numpy array for convenience
    if isinstance(scaled_data, (int, float)):
        scaled_data_array = np.array([scaled_data], dtype=float)
    elif isinstance(scaled_data, list):
        scaled_data_array = np.array(scaled_data, dtype=float)
    elif isinstance(scaled_data, np.ndarray):
        if not np.issubdtype(scaled_data.dtype, np.number):
            raise ValueError("numpy array must contain numeric data.")
        scaled_data_array = scaled_data.astype(float)
    else:
        raise ValueError("Unsupported data type. Please use int, float, list, or numpy.ndarray.")

    # Ensure min_val < max_val
    if isinstance(min_val, (int, float)):
        min_val = np.array([min_val] * len(scaled_data_array), dtype=float).reshape(scaled_data_array.shape)
    elif isinstance(min_val, list):
        min_val = np.array(min_val, dtype=float).reshape(scaled_data_array.shape)
    elif isinstance(min_val, np.ndarray):
        if not np.issubdtype(min_val.dtype, np.number):
            raise ValueError("numpy array must contain numeric data.")
    else:
        raise ValueError("Unsupported data type. Please use int, float, list, or numpy.ndarray.")

    if isinstance(max_val, (int, float)):
        max_val = np.array([max_val] * len(scaled_data_array), dtype=float).reshape(scaled_data_array.shape)
    elif isinstance(max_val, list):
        max_val = np.array(max_val, dtype=float).reshape(scaled_data_array.shape)
    elif isinstance(max_val, np.ndarray):
        if not np.issubdtype(max_val.dtype, np.number):
            raise ValueError("numpy array must contain numeric data.")
    else:
        raise ValueError("Unsupported data type. Please use int, float, list, or numpy.ndarray.")

    if (min_val >= max_val).any():
        raise ValueError("min_val must be less than max_val.")

    # Unscale data to its original range
    original_data = min_val + (scaled_data_array + 1) * (max_val - min_val) / 2

    # Convert back to the original input type if necessary
    if isinstance(scaled_data, (int, float)):
        return original_data[0]
    elif isinstance(scaled_data, list):
        return original_data.tolist()
    return original_data
