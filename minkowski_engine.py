# -*- coding: utf-8 -*-
import numpy as np
from scipy.spatial import ConvexHull

class MinkowskiEngine:
    def __init__(self):
        print("[MinkowskiEngine] 初始化调控能力映射引擎...")

    def minkowski_sum_2d(self, poly1, poly2):
        """
        获取两个二维多边形的闵可夫斯基和并返回凸包点
        """
        sums = np.array([v1 + v2 for v1 in poly1 for v2 in poly2])
        hull = ConvexHull(sums)
        return sums[hull.vertices]

    def get_polytope_equations(self, pv_capacity, ev_capacity, ess_capacity=0.0):
        """
        提取多变量调控多面体可行域（Ax <= b）
        """
        pv_poly = np.array([
            [0, -0.05 * pv_capacity], [pv_capacity, -0.02 * pv_capacity],
            [pv_capacity, 0.08 * pv_capacity], [0, 0.1 * pv_capacity]
        ])

        ev_poly = np.array([
            [-ev_capacity * 0.8, -0.25 * ev_capacity], [ev_capacity * 0.8, -0.1 * ev_capacity],
            [0.6 * ev_capacity, 0.3 * ev_capacity], [-0.3 * ev_capacity, 0.2 * ev_capacity]
        ])

        flexibility_poly = self.minkowski_sum_2d(pv_poly, ev_poly)

        if ess_capacity > 0.0:
            ess_poly = np.array([
                [-0.8 * ess_capacity, -0.1 * ess_capacity], 
                [ess_capacity, -0.25 * ess_capacity], 
                [ess_capacity, 0.25 * ess_capacity]
            ])
            flexibility_poly = self.minkowski_sum_2d(flexibility_poly, ess_poly)

        hull = ConvexHull(flexibility_poly)
        coefficients = hull.equations

        A_matrix = coefficients[:, :-1]
        b_vector = -coefficients[:, -1]

        # 添加缓冲保护避免边界被逼近收敛到不可行
        return A_matrix, b_vector + 1e-4, flexibility_poly