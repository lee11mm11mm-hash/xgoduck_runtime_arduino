"""Spatial 8x8 ToF sector analysis for autonomous obstacle avoidance and turn selection.

Reuses the existing 5 Hz ToFMonitor cache in the motion process; never adds MCU RPCs.
"""
import math
import statistics
import time


class ToFSpatialNavigator:
    """Computes left/center/right clearances, turn hysteresis, and floor-edge anomaly hints."""

    def __init__(self, *, rows=(1, 6), left_cols=(0, 3), center_cols=(2, 6), right_cols=(5, 8),
                 floor_rows=(6, 8), max_age_ms=600.0, avoid_mm=320.0, clear_mm=420.0,
                 close_mm=170.0, side_tight_mm=260.0, turn_lock_s=1.8, clock=time.monotonic):
        self.rows = tuple(rows)
        self.left_cols = tuple(left_cols)
        self.center_cols = tuple(center_cols)
        self.right_cols = tuple(right_cols)
        self.floor_rows = tuple(floor_rows)
        self.max_age_ms = float(max_age_ms)
        self.avoid_mm = float(avoid_mm)
        self.clear_mm = float(clear_mm)
        self.close_mm = float(close_mm)
        self.side_tight_mm = float(side_tight_mm)
        self.turn_lock_s = float(turn_lock_s)
        self.clock = clock

        self._locked_dir = None
        self._locked_until = float('-inf')
        self._avoiding = False
        self._floor_baseline_mm = None
        self._last_snapshot = dict(available=False, action='unavailable', reason='ToF 尚未就绪')

    @staticmethod
    def _sector_values(grid, row_range, col_range):
        vals = []
        for row in grid[row_range[0]:row_range[1]]:
            for v in row[col_range[0]:col_range[1]]:
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                    vals.append(float(v))
        vals.sort()
        return vals

    @staticmethod
    def _robust_near(vals):
        if not vals:
            return None
        if len(vals) >= 4:
            # 20th-percentile-like index resists single noisy speckle pixels while catching obstacles.
            return vals[1]
        return vals[0]

    def reset(self):
        self._locked_dir = None
        self._locked_until = float('-inf')
        self._avoiding = False
        self._floor_baseline_mm = None

    def analyze(self, sensor_frame, *, moving_forward=False):
        now = self.clock()
        frame = sensor_frame if isinstance(sensor_frame, dict) else {}
        grid = frame.get('grid_mm')
        age = frame.get('age_ms')
        seq = frame.get('seq')
        valid_grid = (isinstance(grid, list) and len(grid) == 8
                      and all(isinstance(r, list) and len(r) == 8 for r in grid))
        fresh = (frame.get('state') == 'ranging' and frame.get('fresh') is True
                 and isinstance(seq, int) and seq > 0
                 and not isinstance(age, bool) and isinstance(age, (int, float))
                 and math.isfinite(age) and 0 <= age <= self.max_age_ms)
        if not (valid_grid and fresh):
            reason = frame.get('error_message') or f"ToF 状态不可用 ({frame.get('state', 'unknown')})"
            snap = dict(available=False, action='unavailable', turn_direction=None,
                        left_mm=None, center_mm=None, right_mm=None, floor_mm=None,
                        edge_hazard=False, age_ms=age, seq=seq, reason=reason)
            self._last_snapshot = snap
            return snap

        left_vals = self._sector_values(grid, self.rows, self.left_cols)
        center_vals = self._sector_values(grid, self.rows, self.center_cols)
        right_vals = self._sector_values(grid, self.rows, self.right_cols)
        floor_vals = self._sector_values(grid, self.floor_rows, (2, 6))

        if not (left_vals or center_vals or right_vals):
            snap = dict(available=False, action='unavailable', turn_direction=None,
                        left_mm=None, center_mm=None, right_mm=None, floor_mm=None,
                        edge_hazard=False, age_ms=age, seq=seq, reason='ToF 前方有效区域不足')
            self._last_snapshot = snap
            return snap

        left_mm = self._robust_near(left_vals)
        center_mm = self._robust_near(center_vals)
        right_mm = self._robust_near(right_vals)
        floor_mm = float(statistics.median(floor_vals)) if floor_vals else None

        # Best-effort floor drop-off heuristic (does not replace physical supervision on elevated surfaces).
        edge_hazard = False
        if floor_mm is not None and 160.0 <= floor_mm <= 650.0 and (center_mm is None or center_mm > 380.0):
            if self._floor_baseline_mm is None:
                self._floor_baseline_mm = floor_mm
            elif not moving_forward or abs(floor_mm - self._floor_baseline_mm) < 180.0:
                self._floor_baseline_mm = 0.85 * self._floor_baseline_mm + 0.15 * floor_mm
        if self._floor_baseline_mm is not None and moving_forward:
            if floor_mm is not None and floor_mm > self._floor_baseline_mm + 450.0:
                edge_hazard = True
            elif floor_mm is None and (left_vals or right_vals):
                edge_hazard = True

        l_score = left_mm if left_mm is not None else 2500.0
        r_score = right_mm if right_mm is not None else 2500.0
        c_val = center_mm if center_mm is not None else 2500.0

        def choose_turn():
            if self._locked_dir is not None and now < self._locked_until:
                return self._locked_dir
            chosen = 'left' if l_score >= r_score + 30.0 else 'right' if r_score > l_score + 30.0 else (self._locked_dir or 'left')
            self._locked_dir = chosen
            self._locked_until = now + self.turn_lock_s
            return chosen

        if edge_hazard:
            self._avoiding = True
            turn_dir = choose_turn()
            action, reason = 'back_and_turn', '前方地面落差突变，停止前进并后退转向'
        elif c_val <= self.close_mm or (c_val <= self.avoid_mm and l_score <= self.side_tight_mm and r_score <= self.side_tight_mm):
            self._avoiding = True
            turn_dir = choose_turn()
            action, reason = 'back_and_turn', f'前方 {c_val/10:.0f} cm 近距受阻，后退并向{"左" if turn_dir == "left" else "右"}转向'
        elif c_val <= self.avoid_mm or (self._avoiding and c_val < self.clear_mm):
            self._avoiding = True
            turn_dir = choose_turn()
            action = 'turn_left' if turn_dir == 'left' else 'turn_right'
            reason = f'前方 {c_val/10:.0f} cm 有障碍，向{"左" if turn_dir == "left" else "右"}绕行'
        else:
            self._avoiding = False
            if now >= self._locked_until:
                self._locked_dir = None
            turn_dir = None
            action, reason = 'clear', '前方净空良好'

        snap = dict(
            available=True,
            action=action,
            turn_direction=turn_dir,
            left_mm=round(left_mm, 1) if left_mm is not None else None,
            center_mm=round(center_mm, 1) if center_mm is not None else None,
            right_mm=round(right_mm, 1) if right_mm is not None else None,
            floor_mm=round(floor_mm, 1) if floor_mm is not None else None,
            edge_hazard=edge_hazard,
            age_ms=round(float(age), 1),
            seq=seq,
            reason=reason,
        )
        self._last_snapshot = snap
        return snap

    def status(self):
        return dict(self._last_snapshot)
