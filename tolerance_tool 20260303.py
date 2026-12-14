import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from matplotlib.animation import FuncAnimation
import matplotlib.colors as mcolors
import math

# ==========================================
# 0. 启动画面 (Splash Screen)
# ==========================================

class SplashScreen:
    def __init__(self, root, on_complete_callback):
        self.root = root
        self.on_complete = on_complete_callback
        self.root.title("Loading...")
        
        w, h = 800, 500
        ws = self.root.winfo_screenwidth()
        hs = self.root.winfo_screenheight()
        x = (ws/2) - (w/2)
        y = (hs/2) - (h/2)
        self.root.geometry('%dx%d+%d+%d' % (w, h, x, y))
        self.root.overrideredirect(True)

        self.canvas = tk.Canvas(root, width=w, height=h, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", lambda e: self.finish())

        self.canvas.create_text(w/2, h/2 + 130, text="Rotation fit analysis tool", 
                                font=("Helvetica", 26, "bold"), fill="white")

        self.angle = 0
        self.running = True
        self.animate_gears()
        self.root.after(4000, self.finish)

    def draw_gear(self, cx, cy, radius, teeth, color, rotation_offset, direction):
        points = []
        angle_step = 2 * math.pi / (teeth * 2)
        inner_radius = radius * 0.8
        
        for i in range(teeth * 2):
            theta = i * angle_step + (self.angle * direction * 0.05) + rotation_offset
            r = radius if i % 2 == 0 else inner_radius
            x = cx + r * math.cos(theta)
            y = cy + r * math.sin(theta)
            points.append(x)
            points.append(y)
        
        self.canvas.create_polygon(points, fill=color, outline="white", width=2, tags="gear")
        r_hole = radius * 0.3
        self.canvas.create_oval(cx-r_hole, cy-r_hole, cx+r_hole, cy+r_hole, 
                                fill="#1e1e1e", outline="white", width=2, tags="gear")

    def animate_gears(self):
        if not self.running: return
        self.canvas.delete("gear")
        self.canvas.delete("highlight")
        
        cx, cy = 400, 200
        r = 60
        self.draw_gear(cx - r - 5, cy, r, 12, "#008b8b", 0, 1)
        self.draw_gear(cx + r + 5, cy, r, 12, "#cd5c5c", 0.26, -1)
        
        mesh_x, mesh_y = cx, cy
        glow_size = 10 + 5 * math.sin(self.angle * 0.2)
        self.canvas.create_oval(mesh_x - glow_size, mesh_y - glow_size, 
                                mesh_x + glow_size, mesh_y + glow_size, 
                                fill="", outline="#ffff00", width=2, tags="highlight")
        
        self.angle += 1
        self.root.after(30, self.animate_gears)

    def finish(self):
        if not self.running: return 
        self.running = False
        self.canvas.destroy()
        self.root.overrideredirect(False)
        
        w, h = 1550, 950
        ws = self.root.winfo_screenwidth()
        hs = self.root.winfo_screenheight()
        x = (ws/2) - (w/2)
        y = (hs/2) - (h/2)
        self.root.geometry('%dx%d+%d+%d' % (w, h, x, y))
        self.on_complete()


# ==========================================
# 1. 数学核心库
# ==========================================

def normalize(v):
    norm = np.linalg.norm(v)
    return v if norm == 0 else v / norm

def get_rotation_matrix(axis_start, axis_end, theta_deg):
    """罗德里格旋转公式"""
    axis = np.array(axis_end) - np.array(axis_start)
    axis = normalize(axis)
    u, v, w = axis
    theta = np.radians(theta_deg)
    cos_t = np.cos(theta); sin_t = np.sin(theta); m_cos = 1 - cos_t

    M = np.array([
        [u*u*m_cos + cos_t,      u*v*m_cos - w*sin_t,  u*w*m_cos + v*sin_t],
        [v*u*m_cos + w*sin_t,    v*v*m_cos + cos_t,    v*w*m_cos - u*sin_t],
        [w*u*m_cos - v*sin_t,    w*v*m_cos + u*sin_t,  w*w*m_cos + cos_t]
    ])
    origin = np.array(axis_start)

    def rotate_point(p):
        return np.dot(M, p - origin) + origin
    return rotate_point

def closest_distance_segment_to_segment(p1, p2, q1, q2):
    """计算空间两线段最短距离"""
    u = p2 - p1; v = q2 - q1; w = p1 - q1
    a = np.dot(u, u); b = np.dot(u, v); c = np.dot(v, v)
    d = np.dot(u, w); e = np.dot(v, w)
    D = a * c - b * b
    sc, sN, sD = 0.0, D, D
    tc, tN, tD = 0.0, D, D
    SMALL_NUM = 1e-8

    if D < SMALL_NUM:
        sN = 0.0; sD = 1.0; tN = e; tD = c
    else:
        sN = (b * e - c * d); tN = (a * e - b * d)
        if sN < 0.0: sN = 0.0; tN = e; tD = c
        elif sN > sD: sN = sD; tN = e + b; tD = c
    
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0: sN = 0.0
        elif -d > a: sN = sD
        else: sN = -d; sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0: sN = 0.0
        elif (-d + b) > a: sN = sD
        else: sN = (-d + b); sD = a
            
    sc = 0.0 if abs(sN) < SMALL_NUM else sN / sD
    tc = 0.0 if abs(tN) < SMALL_NUM else tN / tD
    
    P_closest = p1 + sc * u
    Q_closest = q1 + tc * v
    dist = np.linalg.norm(P_closest - Q_closest)
    return dist, P_closest, Q_closest

def generate_arc_points(axis_start, axis_end, point, angle_start, angle_end, num_pts=60):
    """生成一个点绕轴旋转的弧线轨迹点"""
    angles = np.linspace(angle_start, angle_end, num_pts)
    pts = []
    for a in angles:
        rot = get_rotation_matrix(axis_start, axis_end, a)
        pts.append(rot(point))
    return np.array(pts)

def generate_swept_surface(axis_start, axis_end, seg_p1, seg_p2, 
                           angle_start, angle_end, n_angle=40, n_seg=10):
    """生成线段绕轴旋转扫掠出的曲面网格"""
    angles = np.linspace(angle_start, angle_end, n_angle)
    ts = np.linspace(0, 1, n_seg)
    X = np.zeros((n_angle, n_seg))
    Y = np.zeros((n_angle, n_seg))
    Z = np.zeros((n_angle, n_seg))
    for i, a in enumerate(angles):
        rot = get_rotation_matrix(axis_start, axis_end, a)
        p1r = rot(seg_p1)
        p2r = rot(seg_p2)
        for j, t in enumerate(ts):
            pt = p1r + t * (p2r - p1r)
            X[i, j] = pt[0]
            Y[i, j] = pt[1]
            Z[i, j] = pt[2]
    return X, Y, Z

def create_flat_panel(seg_p1, seg_p2, width_vec, offset=0.0):
    """在线段两侧创建一个薄板多边形用于零件示意"""
    half_w = normalize(width_vec) * 0.3
    corners = np.array([
        seg_p1 - half_w,
        seg_p1 + half_w,
        seg_p2 + half_w,
        seg_p2 - half_w
    ])
    return corners


# ==========================================
# 2. UI 组件
# ==========================================

class VectorEntry(ttk.Frame):
    def __init__(self, parent, label_text, default_vals=(0,0,0)):
        super().__init__(parent)
        self.pack(fill=tk.X, pady=2, padx=5)
        ttk.Label(self, text=label_text, width=25, anchor="w", 
                  font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        self.entries = []
        for i, val in enumerate(default_vals):
            ttk.Label(self, text=["X", "Y", "Z"][i], width=2, foreground="gray").pack(side=tk.LEFT)
            e = ttk.Entry(self, width=9)
            e.insert(0, str(val))
            e.pack(side=tk.LEFT, padx=1)
            self.entries.append(e)
    def get_values(self):
        try: return np.array([float(e.get()) for e in self.entries])
        except: return np.zeros(3)

class TolEntry(ttk.Frame):
    def __init__(self, parent, label_text, default_vals=(0.0, -0.05)):
        super().__init__(parent)
        self.pack(fill=tk.X, pady=2, padx=5)
        ttk.Label(self, text=label_text, width=25, anchor="w", 
                  font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        
        ttk.Label(self, text="Upp(+):", font=("Arial", 8), foreground="#555").pack(side=tk.LEFT)
        self.e_up = ttk.Entry(self, width=6)
        self.e_up.insert(0, str(default_vals[0]))
        self.e_up.pack(side=tk.LEFT, padx=2)
        
        ttk.Label(self, text="Low(-):", font=("Arial", 8), foreground="#555").pack(side=tk.LEFT)
        self.e_low = ttk.Entry(self, width=6)
        self.e_low.insert(0, str(default_vals[1]))
        self.e_low.pack(side=tk.LEFT, padx=2)
        
    def get_values(self):
        try: return float(self.e_up.get()), float(self.e_low.get())
        except: return 0.0, 0.0

class ValueEntry(ttk.Frame):
    def __init__(self, parent, label_text, default_val, unit=""):
        super().__init__(parent)
        self.pack(fill=tk.X, pady=2, padx=5)
        ttk.Label(self, text=label_text, width=25, anchor="w", 
                  font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        self.e = ttk.Entry(self, width=10)
        self.e.insert(0, str(default_val))
        self.e.pack(side=tk.LEFT)
        if unit: ttk.Label(self, text=unit).pack(side=tk.LEFT)
    def get_value(self):
        try: return float(self.e.get())
        except: return 0.0

class RotationConfig(ttk.Frame):
    def __init__(self, parent, default_p1, default_p2, default_ang=0, default_dir="CCW"):
        super().__init__(parent)
        self.pack(fill=tk.X, pady=5, padx=5)
        
        lbl_info = ttk.Label(self, text="说明: 输入零件上配合边缘的两个端点坐标\n"
                             "(Desc: Two points defining the mating edge)", 
                             foreground="gray", font=("Arial", 8))
        lbl_info.pack(anchor="w", padx=5)

        self.p1 = VectorEntry(self, "特征起点 P1 (Start):", default_p1)
        self.p2 = VectorEntry(self, "特征终点 P2 (End):", default_p2)
        
        f2 = ttk.Frame(self); f2.pack(fill=tk.X, pady=5, padx=20)
        
        ttk.Label(f2, text="旋转范围 Angle Range (°):", 
                  font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        self.e_angle = ttk.Entry(f2, width=6)
        self.e_angle.insert(0, str(default_ang))
        self.e_angle.pack(side=tk.LEFT, padx=5)
        
        self.dir_var = tk.StringVar(value=default_dir)
        ttk.Radiobutton(f2, text="CCW (逆/+)", variable=self.dir_var, value="CCW").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(f2, text="CW (顺/-)", variable=self.dir_var, value="CW").pack(side=tk.LEFT)
        
        self.flip_axis_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f2, text="反转轴向 (Flip Axis)", 
                        variable=self.flip_axis_var).pack(side=tk.LEFT, padx=10)

    def get_config(self):
        try: ang = float(self.e_angle.get())
        except: ang = 0.0
        return (self.p1.get_values(), self.p2.get_values(), ang, 
                self.dir_var.get(), self.flip_axis_var.get())


# ==========================================
# 3. 主程序逻辑
# ==========================================

class ToleranceAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Rotation fit analysis tool")
        
        top_banner = tk.Frame(root, bg="#f0f0f0", height=40)
        top_banner.pack(fill=tk.X)
        tk.Label(top_banner, text="Rotation fit analysis tool", 
                 font=("Microsoft YaHei", 14, "bold"), bg="#f0f0f0", fg="#333").pack(pady=10)

        pane = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.left_frame = ttk.Frame(pane, width=600)
        pane.add(self.left_frame, weight=1)
        
        canvas = tk.Canvas(self.left_frame)
        sb = ttk.Scrollbar(self.left_frame, orient="vertical", command=canvas.yview)
        self.scroll_frame = ttk.Frame(canvas)
        self.scroll_frame.bind("<Configure>", 
                               lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.right_frame = ttk.Frame(pane)
        pane.add(self.right_frame, weight=2)
        
        self.inputs = {}
        self.worst_case_result = None
        
        self.create_inputs()
        self.create_outputs()

    def create_inputs(self):
        def create_section(title_text, subtitle_text=""):
            lf = ttk.LabelFrame(self.scroll_frame, text=title_text, padding=(5, 5))
            lf.pack(fill=tk.X, pady=10, padx=10)
            if subtitle_text:
                ttk.Label(lf, text=subtitle_text, foreground="#666666", 
                          font=("Arial", 8), wraplength=500).pack(anchor="w", pady=(0, 5))
            return lf

        # 1. Base A
        s1 = create_section("1. 底座旋转轴 A (Base Axis A)", 
                            "说明: 请输入底座上旋转轴线的任意两个端点坐标。\n"
                            "(Desc: Input two points defining the rotation axis center line.)")
        self.inputs['ap1'] = VectorEntry(s1, "轴起点 (Axis Start):", (49.25, -8.1, -156.11))
        self.inputs['ap2'] = VectorEntry(s1, "轴终点 (Axis End):", (47.75, -8.1, -156.11))
        self.inputs['ad'] = ValueEntry(s1, "轴直径 (Shaft Dia):", 0.0)
        self.inputs['ad_tol'] = TolEntry(s1, "轴径公差 (Dia Tolerance):", (0.0, -0.05))
        self.inputs['a_pos'] = ValueEntry(s1, "位置度 (Position ⌖):", 0.2)

        # 2. Base B
        s2 = create_section("2. 底座旋转轴 B (Base Axis B)")
        self.inputs['bp1'] = VectorEntry(s2, "轴起点 (Axis Start):", (55.587, 12.981, -137.536))
        self.inputs['bp2'] = VectorEntry(s2, "轴终点 (Axis End):", (53.637, 12.982, -138.058))
        self.inputs['bd'] = ValueEntry(s2, "轴直径 (Shaft Dia):", 3.0)
        self.inputs['bd_tol'] = TolEntry(s2, "轴径公差 (Dia Tolerance):", (0.0, -0.05))
        self.inputs['b_pos'] = ValueEntry(s2, "位置度 (Position ⌖):", 0.2)

        # 3. Part A
        s3 = create_section("3. 旋转零件 A (Rotating Part A)")
        self.inputs['ah'] = ValueEntry(s3, "配合孔径 (Hole Dia):", 0.0)
        self.inputs['ah_tol'] = TolEntry(s3, "  ↳ 公差 (Tolerance):", (0.05, 0.0))
        self.inputs['a_rot'] = RotationConfig(
            s3, 
            default_p1=(52, 1.736, -129.051), 
            default_p2=(50.1, 3.627, -129.24),
            default_ang=5.7, default_dir="CCW"
        )
        self.inputs['a_prof'] = ValueEntry(s3, "特征轮廓度 (Profile ⌓):", 0.5)
        ttk.Label(s3, text="说明: 该特征相对转轴的轮廓度 "
                  "(Profile of this feature relative to rotation axis)", 
                  foreground="#666", font=("Arial", 8)).pack(anchor="w", padx=25, pady=(0,5))
        # 轴向限位 (Axial stop) - 新增
        self.inputs['a_axial_stop'] = ValueEntry(s3, "轴向限位尺寸 (Axial Stop):", 0.0, "mm")
        self.inputs['a_axial_tol'] = TolEntry(s3, "  ↳ 公差 (Tolerance):", (0.0, -0.05))
        # 轴向限位空间 (Axial space) - 新增
        self.inputs['a_axial_space'] = ValueEntry(s3, "轴向限位空间 (Axial Space):", 0.0, "mm")
        self.inputs['a_axial_space_tol'] = TolEntry(s3, "  ↳ 公差 (Tolerance):", (0.0, -0.05))

        # 4. Part B
        s4 = create_section("4. 旋转零件 B (Rotating Part B)")
        self.inputs['bh'] = ValueEntry(s4, "配合孔径 (Hole Dia):", 3.0)
        self.inputs['bh_tol'] = TolEntry(s4, "  ↳ 公差 (Tolerance):", (0.05, 0.0))
        self.inputs['b_rot'] = RotationConfig(
            s4, 
            default_p1=(51.028, 3.334, -129.869), 
            default_p2=(50.598, 3.334, -129.984),
            default_ang=10.0, default_dir="CW"
        )
        self.inputs['b_prof'] = ValueEntry(s4, "特征轮廓度 (Profile ⌓):", 0.2)
        ttk.Label(s4, text="说明: 该特征相对转轴的轮廓度 "
                  "(Profile of this feature relative to rotation axis)", 
                  foreground="#666", font=("Arial", 8)).pack(anchor="w", padx=25, pady=(0,5))
        # 对手件轴向限位空间 (Mating part axial space) - 新增
        self.inputs['b_axial_space'] = ValueEntry(s4, "轴向限位空间 (Axial Space):", 0.0, "mm")
        self.inputs['b_axial_tol'] = TolEntry(s4, "  ↳ 公差 (Tolerance):", (0.0, -0.05))
        # 轴向限位尺寸 (Axial stop) - 新增
        self.inputs['b_axial_stop'] = ValueEntry(s4, "轴向限位尺寸 (Axial Stop):", 0.0, "mm")
        self.inputs['b_axial_stop_tol'] = TolEntry(s4, "  ↳ 公差 (Tolerance):", (0.0, -0.05))

        # 5. Criteria
        s5 = create_section("5. 判定标准 (Criteria)")
        self.inputs['min_gap'] = ValueEntry(s5, "目标最小间隙 (Target Min Gap):", 0.0)
        self.inputs['max_gap'] = ValueEntry(s5, "目标最大间隙 (Target Max Gap):", 2.0)

        # ============================================================
        # 6. 重力影响设置 (Gravity Effect) -> [这里仅修改了UI]
        # ============================================================
        s_gravity = create_section("6. 重力影响 (Gravity Effect - Optional)",
                                   "说明: 当间隙配合的孔轴轴线平行于地面时，轴因重力始终偏向一侧。\n"
                                   "启用后，间隙浮动将不再随机分布，而是固定偏向重力方向的最大值。\n"
                                   "(Desc: When shaft axis is horizontal, shaft sits at bottom of hole due to gravity.)")
        
        self.gravity_enabled = tk.BooleanVar(value=False)
        grav_check = ttk.Checkbutton(s_gravity, text="启用重力影响 (Enable Gravity Effect)", 
                                     variable=self.gravity_enabled, 
                                     command=self._on_gravity_toggle)
        grav_check.pack(anchor="w", padx=5, pady=5)
        
        self.gravity_options_frame = ttk.Frame(s_gravity)
        self.gravity_options_frame.pack(fill=tk.X, padx=20, pady=5)
        
        # 重力方向选择
        ttk.Label(self.gravity_options_frame, text="重力方向 (Gravity Direction):", 
                  font=("Microsoft YaHei", 9)).pack(anchor="w")
        
        self.gravity_direction = tk.StringVar(value="-Z")
        
        dir_frame1 = ttk.Frame(self.gravity_options_frame)
        dir_frame1.pack(anchor="w", padx=10, pady=2)
        for txt, val in [("+X", "+X"), ("-X", "-X"), ("+Y", "+Y"), 
                         ("-Y", "-Y"), ("+Z", "+Z"), ("-Z", "-Z")]:
            ttk.Radiobutton(dir_frame1, text=txt, variable=self.gravity_direction, 
                           value=val).pack(side=tk.LEFT, padx=5)
        
        dir_frame2 = ttk.Frame(self.gravity_options_frame)
        dir_frame2.pack(anchor="w", padx=10, pady=2)
        ttk.Radiobutton(dir_frame2, text="自定义 (Custom):", variable=self.gravity_direction, 
                       value="Custom").pack(side=tk.LEFT, padx=5)
        
        self.gravity_custom = VectorEntry(dir_frame2, "", (0, 0, -1))
        # 取消VectorEntry默认的pack，重新pack到dir_frame2
        self.gravity_custom.pack_forget()
        self.gravity_custom.pack(side=tk.LEFT)
        
        # --- [这里是修改点] 应用到哪个轴及配合模式 ---
        apply_frame = ttk.Frame(self.gravity_options_frame)
        apply_frame.pack(anchor="w", padx=10, pady=5)
        ttk.Label(apply_frame, text="应用到 (Apply to):", 
                  font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        
        self.gravity_apply_a = tk.BooleanVar(value=True)
        self.gravity_apply_b = tk.BooleanVar(value=True)
        self.grav_mode_a = tk.StringVar(value="孔固定, 轴自由下坠")
        self.grav_mode_b = tk.StringVar(value="孔固定, 轴自由下坠")

        f_a = ttk.Frame(apply_frame)
        f_a.pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(f_a, text="轴A (Axis A)", variable=self.gravity_apply_a).pack(side=tk.TOP, anchor="w")
        ttk.Combobox(f_a, textvariable=self.grav_mode_a, values=["孔固定, 轴自由下坠", "轴固定, 孔自由下坠"], width=18, state="readonly").pack(side=tk.TOP)

        f_b = ttk.Frame(apply_frame)
        f_b.pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(f_b, text="轴B (Axis B)", variable=self.gravity_apply_b).pack(side=tk.TOP, anchor="w")
        ttk.Combobox(f_b, textvariable=self.grav_mode_b, values=["孔固定, 轴自由下坠", "轴固定, 孔自由下坠"], width=18, state="readonly").pack(side=tk.TOP)
        # --- 修改点结束 ---
        
        # 初始隐藏选项
        self.gravity_options_frame.pack_forget()

        # 7. Diagnosis Tool (原来的6)
        s6 = create_section("🔍 诊断工具 (Diagnosis)")
        f_dia = ttk.Frame(s6)
        f_dia.pack(pady=5)
        ttk.Label(f_dia, text="A 转角 (Angle A):").pack(side=tk.LEFT)
        self.dia_a = ttk.Entry(f_dia, width=6)
        self.dia_a.insert(0, "0")
        self.dia_a.pack(side=tk.LEFT, padx=5)
        ttk.Label(f_dia, text="B 转角 (Angle B):").pack(side=tk.LEFT)
        self.dia_b = ttk.Entry(f_dia, width=6)
        self.dia_b.insert(0, "3.3")
        self.dia_b.pack(side=tk.LEFT, padx=5)
        ttk.Button(s6, text="▶ 计算单点 (Calc Single Point)", 
                   command=self.run_diagnosis).pack(fill=tk.X, padx=5, pady=5)
        
        # 8. Simulation Settings (原来的7)
        s7 = create_section("⚙️ 模拟设置 (Simulation Settings)")
        self.inputs['sim_count'] = ValueEntry(s7, "模拟次数 (Simulation Count):", 1000000, "次")

        bf = ttk.Frame(self.scroll_frame)
        bf.pack(fill=tk.X, pady=20, padx=10)
        ttk.Button(bf, text="📊 运行全量分析 (Run Analysis)", 
                   command=self.run_analysis).pack(fill=tk.X, pady=5, ipady=8)
        ttk.Button(bf, text="🎥 3D 动画验证 (3D Animation)", 
                   command=self.show_3d_animation).pack(fill=tk.X, pady=5, ipady=8)

    # [新增] 重力开关回调
    def _on_gravity_toggle(self):
        if self.gravity_enabled.get():
            self.gravity_options_frame.pack(fill=tk.X, padx=20, pady=5)
        else:
            self.gravity_options_frame.pack_forget()

    # [新增] 获取重力方向向量
    def _get_gravity_vector(self):
        """返回归一化的重力方向向量"""
        direction_map = {
            "+X": np.array([1, 0, 0]),
            "-X": np.array([-1, 0, 0]),
            "+Y": np.array([0, 1, 0]),
            "-Y": np.array([0, -1, 0]),
            "+Z": np.array([0, 0, 1]),
            "-Z": np.array([0, 0, -1]),
        }
        d = self.gravity_direction.get()
        if d == "Custom":
            v = self.gravity_custom.get_values()
            norm = np.linalg.norm(v)
            if norm < 1e-9:
                return np.array([0, 0, -1])
            return v / norm
        return direction_map.get(d, np.array([0, 0, -1]))

    # [新增] 计算重力导致的浮动偏移（单个轴孔对）
    def _compute_gravity_float(self, axis_p1, axis_p2, gap_radial, N):
        """
        当重力启用时，轴在孔中始终贴向重力方向的最低点。
        偏移量 = gap_radial（半径间隙），方向为重力在垂直于轴线的平面上的投影。
        返回沿重力投影方向的最大偏移（确定性，非随机）。
        """
        gravity_vec = self._get_gravity_vector()
        
        # 轴线方向
        axis_dir = normalize(np.array(axis_p2) - np.array(axis_p1))
        
        # 重力在垂直于轴线平面上的投影
        gravity_proj = gravity_vec - np.dot(gravity_vec, axis_dir) * axis_dir
        proj_norm = np.linalg.norm(gravity_proj)
        
        if proj_norm < 1e-9:
            # 重力方向与轴线平行，无侧向偏移
            return np.zeros(N)
        
        # 轴始终偏向重力投影方向的最大值
        # 偏移量 = 半径间隙 = gap_radial
        return gap_radial  # 返回确定性的最大偏移量

    def create_outputs(self):
        lbl = tk.Label(self.right_frame, text="分析日志 (Analysis Log)", 
                       font=("Microsoft YaHei", 10, "bold"), anchor="w")
        lbl.pack(fill=tk.X, padx=5, pady=(10,0))
        self.log = tk.Text(self.right_frame, height=20, width=60, font=("Consolas", 10))
        self.log.pack(fill=tk.X, padx=5, pady=5)
        lbl2 = tk.Label(self.right_frame, text="分布图表 (Distribution Plot)", 
                        font=("Microsoft YaHei", 10, "bold"), anchor="w")
        lbl2.pack(fill=tk.X, padx=5, pady=(5,0))
        self.plot_area = ttk.Frame(self.right_frame)
        self.plot_area.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def get_geometry_at_angles_with_settings(self, ta_val, tb_val):
        ap1 = self.inputs['ap1'].get_values()
        ap2 = self.inputs['ap2'].get_values()
        bp1 = self.inputs['bp1'].get_values()
        bp2 = self.inputs['bp2'].get_values()
        fa1, fa2, _, dir_a, flip_a = self.inputs['a_rot'].get_config()
        fb1, fb2, _, dir_b, flip_b = self.inputs['b_rot'].get_config()
        if flip_a: ap1, ap2 = ap2, ap1
        if flip_b: bp1, bp2 = bp2, bp1
        sign_a = 1.0 if dir_a == "CCW" else -1.0
        sign_b = 1.0 if dir_b == "CCW" else -1.0
        ra = get_rotation_matrix(ap1, ap2, ta_val * sign_a)
        rb = get_rotation_matrix(bp1, bp2, tb_val * sign_b)
        d, _, _ = closest_distance_segment_to_segment(ra(fa1), ra(fa2), rb(fb1), rb(fb2))
        return d, ta_val * sign_a, tb_val * sign_b

    def run_diagnosis(self):
        try:
            ta = float(self.dia_a.get())
            tb = float(self.dia_b.get())
        except: return
        d, eff_a, eff_b = self.get_geometry_at_angles_with_settings(ta, tb)
        self.log.delete(1.0, tk.END)
        self.log.insert(tk.END, f"Input: A={ta}°, B={tb}°\n"
                        f"Effective: A={eff_a:.2f}°, B={eff_b:.2f}°\n"
                        f"Min Distance: {d:.4f} mm\n")

    def find_worst_case_geometry(self):
        ap1 = self.inputs['ap1'].get_values()
        ap2 = self.inputs['ap2'].get_values()
        bp1 = self.inputs['bp1'].get_values()
        bp2 = self.inputs['bp2'].get_values()
        fa1, fa2, ang_a_rng, dir_a, flip_a = self.inputs['a_rot'].get_config()
        fb1, fb2, ang_b_rng, dir_b, flip_b = self.inputs['b_rot'].get_config()
        if flip_a: ap1, ap2 = ap2, ap1
        if flip_b: bp1, bp2 = bp2, bp1
        sign_a = 1.0 if dir_a == "CCW" else -1.0
        sign_b = 1.0 if dir_b == "CCW" else -1.0
        
        grid_a = np.linspace(0, ang_a_rng * sign_a, 40)
        grid_b = np.linspace(0, ang_b_rng * sign_b, 40)
        min_dist = 1e9
        best_ang_a, best_ang_b = 0, 0
        
        for ta in grid_a:
            ra = get_rotation_matrix(ap1, ap2, ta)
            ca1, ca2 = ra(fa1), ra(fa2)
            for tb in grid_b:
                rb = get_rotation_matrix(bp1, bp2, tb)
                cb1, cb2 = rb(fb1), rb(fb2)
                d, _, _ = closest_distance_segment_to_segment(ca1, ca2, cb1, cb2)
                if d < min_dist:
                    min_dist = d
                    best_ang_a = ta
                    best_ang_b = tb

        # Fine search
        fine_a = np.linspace(best_ang_a - 1, best_ang_a + 1, 20)
        fine_b = np.linspace(best_ang_b - 1, best_ang_b + 1, 20)
        final_min_dist = min_dist
        final_ang_a, final_ang_b = best_ang_a, best_ang_b

        for ta in fine_a:
            if sign_a > 0:
                if ta < -0.1 or ta > ang_a_rng + 0.1: continue
            else:
                if ta > 0.1 or ta < -(ang_a_rng + 0.1): continue
            ra = get_rotation_matrix(ap1, ap2, ta)
            ca1, ca2 = ra(fa1), ra(fa2)
            for tb in fine_b:
                if sign_b > 0:
                    if tb < -0.1 or tb > ang_b_rng + 0.1: continue
                else:
                    if tb > 0.1 or tb < -(ang_b_rng + 0.1): continue
                rb = get_rotation_matrix(bp1, bp2, tb)
                cb1, cb2 = rb(fb1), rb(fb2)
                d, _, _ = closest_distance_segment_to_segment(ca1, ca2, cb1, cb2)
                if d < final_min_dist:
                    final_min_dist = d
                    final_ang_a = ta
                    final_ang_b = tb
        
        self.log.insert(tk.END, f"Worst Case Geo:\n"
                        f" Angle A: {final_ang_a:.2f}°, Angle B: {final_ang_b:.2f}°\n"
                        f" Nominal Gap: {final_min_dist:.4f} mm\n")
        return {'dist': final_min_dist, 'ang_a': final_ang_a, 'ang_b': final_ang_b}

    def generate_random_dimension(self, nom, up, low, N):
        mean = nom + (up + low) / 2.0
        tol_range = up - low
        sigma = tol_range / 6.0 if tol_range > 0 else 0
        if sigma == 0: return np.full(N, nom)
        return np.random.normal(mean, sigma, N)

    def run_analysis(self):
        self.log.delete(1.0, tk.END)
        self.log.insert(tk.END, "⚙️ 开始分析 (Starting Analysis)...\n")
        self.root.update()
        
        self.worst_case_result = self.find_worst_case_geometry()
        nom_dist = self.worst_case_result['dist']
        
        try: N = int(self.inputs['sim_count'].get_value())
        except: N = 100000
            
        self.log.insert(tk.END, "-"*30 + f"\n🎲 蒙特卡罗模拟 (Monte Carlo N={N:,})...\n")
        
        # --- 原有逻辑：计算各公差分量（完全不动） ---
        dev_pos_a = np.random.normal(0, (self.inputs['a_pos'].get_value()/2)/3, N)
        dev_pos_b = np.random.normal(0, (self.inputs['b_pos'].get_value()/2)/3, N)
        dev_prof_a = np.random.normal(0, (self.inputs['a_prof'].get_value()/2)/3, N)
        dev_prof_b = np.random.normal(0, (self.inputs['b_prof'].get_value()/2)/3, N)
        
        ah_nom = self.inputs['ah'].get_value()
        ah_up, ah_low = self.inputs['ah_tol'].get_values()
        ad_nom = self.inputs['ad'].get_value()
        ad_up, ad_low = self.inputs['ad_tol'].get_values()
        
        bh_nom = self.inputs['bh'].get_value()
        bh_up, bh_low = self.inputs['bh_tol'].get_values()
        bd_nom = self.inputs['bd'].get_value()
        bd_up, bd_low = self.inputs['bd_tol'].get_values()

        float_a = np.zeros(N)
        if ah_nom > 0:
            d_s_a = self.generate_random_dimension(ad_nom, ad_up, ad_low, N)
            d_h_a = self.generate_random_dimension(ah_nom, ah_up, ah_low, N)
            gap_a = np.maximum(0, d_h_a - d_s_a)
            float_a = (gap_a/2) * np.cos(np.random.uniform(0, 2*np.pi, N))
            
        float_b = np.zeros(N)
        if bh_nom > 0:
            d_s_b = self.generate_random_dimension(bd_nom, bd_up, bd_low, N)
            d_h_b = self.generate_random_dimension(bh_nom, bh_up, bh_low, N)
            gap_b = np.maximum(0, d_h_b - d_s_b)
            float_b = (gap_b/2) * np.cos(np.random.uniform(0, 2*np.pi, N))

        # --- 新增: 双方轴向蒙特卡罗 (Axial Monte Carlo for both parts) ---
        # Part A: stop & space
        d_stop_a = np.zeros(N)
        d_space_a = np.zeros(N)
        d_stop_b = np.zeros(N)
        d_space_b = np.zeros(N)

        # read inputs safely
        try:
            a_stop_nom = self.inputs['a_axial_stop'].get_value()
            a_stop_up, a_stop_low = self.inputs['a_axial_tol'].get_values()
        except:
            a_stop_nom = 0.0; a_stop_up = 0.0; a_stop_low = 0.0
        try:
            a_space_nom = self.inputs['a_axial_space'].get_value()
            a_space_up, a_space_low = self.inputs['a_axial_space_tol'].get_values()
        except:
            a_space_nom = 0.0; a_space_up = 0.0; a_space_low = 0.0
        try:
            b_stop_nom = self.inputs['b_axial_stop'].get_value()
            b_stop_up, b_stop_low = self.inputs['b_axial_stop_tol'].get_values()
        except:
            b_stop_nom = 0.0; b_stop_up = 0.0; b_stop_low = 0.0
        try:
            b_space_nom = self.inputs['b_axial_space'].get_value()
            b_space_up, b_space_low = self.inputs['b_axial_tol'].get_values()
        except:
            b_space_nom = 0.0; b_space_up = 0.0; b_space_low = 0.0

        if any([a_stop_nom, a_space_nom, b_stop_nom, b_space_nom]):
            d_stop_a = self.generate_random_dimension(a_stop_nom, a_stop_up, a_stop_low, N)
            d_space_a = self.generate_random_dimension(a_space_nom, a_space_up, a_space_low, N)
            d_stop_b = self.generate_random_dimension(b_stop_nom, b_stop_up, b_stop_low, N)
            d_space_b = self.generate_random_dimension(b_space_nom, b_space_up, b_space_low, N)

        # raw clearances (can be negative -> interference at manufacture)
        raw_clear_a = d_space_a - d_stop_a
        raw_clear_b = d_space_b - d_stop_b
        # non-negative internal clearance inside each part
        clear_a = np.maximum(0.0, raw_clear_a)
        clear_b = np.maximum(0.0, raw_clear_b)

        # total available play between the two parts (sum of both internal plays)
        total_play = clear_a + clear_b

        # axial position within the total play: default uniform random within [-play/2, +play/2]
        axial_pos = np.zeros(N)
        mask_play = total_play > 0
        axial_pos[mask_play] = (np.random.uniform(-0.5, 0.5, np.sum(mask_play)) * total_play[mask_play])

        # --- 原有求和逻辑（完全不动） ---
        total_variation = dev_pos_a + dev_pos_b + dev_prof_a + dev_prof_b + float_a + float_b
        sim_gaps = nom_dist + total_variation

        # ============================================================
        # [仅在此处修改] 如果启用重力，在原始结果上叠加真实的3D重力投影偏移
        # ============================================================
        gravity_offset_a = np.zeros(N)
        gravity_offset_b = np.zeros(N)
        
        if self.gravity_enabled.get():
            self.log.insert(tk.END, "🌍 重力影响已启用 (True 3D Gravity Effect Enabled)\n")
            self.log.insert(tk.END, f"   方向: {self.gravity_direction.get()}\n")
            
            g_vec = self._get_gravity_vector()
            
            # 1. 重构最坏情况下的3D姿态，提取干涉测量的空间向量 N_gap (从 Part B 指向 Part A)
            ap1 = self.inputs['ap1'].get_values()
            ap2 = self.inputs['ap2'].get_values()
            bp1 = self.inputs['bp1'].get_values()
            bp2 = self.inputs['bp2'].get_values()
            fa1, fa2, _, dir_a, flip_a = self.inputs['a_rot'].get_config()
            fb1, fb2, _, dir_b, flip_b = self.inputs['b_rot'].get_config()
            
            if flip_a: ap1, ap2 = ap2, ap1
            if flip_b: bp1, bp2 = bp2, bp1
            
            ang_a = self.worst_case_result['ang_a']
            ang_b = self.worst_case_result['ang_b']
            ra = get_rotation_matrix(ap1, ap2, ang_a)
            rb = get_rotation_matrix(bp1, bp2, ang_b)
            ca1, ca2 = ra(fa1), ra(fa2)
            cb1, cb2 = rb(fb1), rb(fb2)
            
            _, pa_worst, pb_worst = closest_distance_segment_to_segment(ca1, ca2, cb1, cb2)
            
            gap_vector = pa_worst - pb_worst
            norm_gap = np.linalg.norm(gap_vector)
            N_gap = gap_vector / norm_gap if norm_gap > 1e-9 else np.array([0, 0, 0])

            # 用来消除无重力状态下加入的无序游隙
            float_a_correction = np.zeros(N)
            float_b_correction = np.zeros(N)

            # 2. 轴A的重力投影与偏移
            if self.gravity_apply_a.get() and ah_nom > 0:
                d_s_a_grav = self.generate_random_dimension(ad_nom, ad_up, ad_low, N)
                d_h_a_grav = self.generate_random_dimension(ah_nom, ah_up, ah_low, N)
                radial_gap_a = np.maximum(0, d_h_a_grav - d_s_a_grav) / 2.0
                
                axis_a_dir = normalize(np.array(ap2) - np.array(ap1))
                g_proj_a = g_vec - np.dot(g_vec, axis_a_dir) * axis_a_dir
                norm_g_a = np.linalg.norm(g_proj_a)
                
                if norm_g_a > 1e-9:
                    Ug_a = g_proj_a / norm_g_a
                    mode_sign_a = 1.0 if self.grav_mode_a.get() == "孔固定, 轴自由下坠" else -1.0
                    proj_factor_a = np.dot(Ug_a, N_gap) * mode_sign_a
                    
                    gravity_offset_a = radial_gap_a * proj_factor_a
                    float_a_correction = -float_a  # 抵消上方代码中错误累加的随机游隙
                    
                    self.log.insert(tk.END, f"   [轴A] 模式: {self.grav_mode_a.get()}\n")
                    self.log.insert(tk.END, f"   [轴A] 投影系数(Dot): {proj_factor_a:+.4f}\n")
                    self.log.insert(tk.END, f"   [轴A] 重力附加偏移均值: {np.mean(gravity_offset_a):+.4f} mm\n")
            
            # 3. 轴B的重力投影与偏移
            if self.gravity_apply_b.get() and bh_nom > 0:
                d_s_b_grav = self.generate_random_dimension(bd_nom, bd_up, bd_low, N)
                d_h_b_grav = self.generate_random_dimension(bh_nom, bh_up, bh_low, N)
                radial_gap_b = np.maximum(0, d_h_b_grav - d_s_b_grav) / 2.0
                
                axis_b_dir = normalize(np.array(bp2) - np.array(bp1))
                g_proj_b = g_vec - np.dot(g_vec, axis_b_dir) * axis_b_dir
                norm_g_b = np.linalg.norm(g_proj_b)
                
                if norm_g_b > 1e-9:
                    Ug_b = g_proj_b / norm_g_b
                    mode_sign_b = 1.0 if self.grav_mode_b.get() == "孔固定, 轴自由下坠" else -1.0
                    proj_factor_b = -np.dot(Ug_b, N_gap) * mode_sign_b
                    
                    gravity_offset_b = radial_gap_b * proj_factor_b
                    float_b_correction = -float_b  # 抵消上方代码中错误累加的随机游隙
                    
                    self.log.insert(tk.END, f"   [轴B] 模式: {self.grav_mode_b.get()}\n")
                    self.log.insert(tk.END, f"   [轴B] 投影系数(Dot): {proj_factor_b:+.4f}\n")
                    self.log.insert(tk.END, f"   [轴B] 重力附加偏移均值: {np.mean(gravity_offset_b):+.4f} mm\n")
            
                # --- 新增: 轴向重力偏置 (Axial gravity bias to one side of the play) ---
                try:
                    axis_a_dir = normalize(np.array(ap2) - np.array(ap1))
                    axis_b_dir = normalize(np.array(bp2) - np.array(bp1))
                    avg_axis = axis_a_dir
                    if np.linalg.norm(axis_a_dir + axis_b_dir) > 1e-9:
                        avg_axis = normalize(axis_a_dir + axis_b_dir)
                    proj_val = np.dot(g_vec, avg_axis)
                except:
                    proj_val = 0.0

                free_condition = False
                if (self.gravity_apply_a.get() and self.grav_mode_a.get() == "孔固定, 轴自由下坠"):
                    free_condition = True
                if (self.gravity_apply_b.get() and self.grav_mode_b.get() == "孔固定, 轴自由下坠"):
                    free_condition = True

                if free_condition and abs(proj_val) > 1e-9 and 'total_play' in locals():
                    sign_ax = 1.0 if proj_val > 0 else -1.0
                    # axial_pos 移到总游隙的一侧极限
                    axial_pos = sign_ax * (total_play / 2.0)
                    self.log.insert(tk.END, f"   轴向重力偏置: 已启用, 投影 = {proj_val:+.4f}, 移位量均值 = {np.mean(axial_pos):+.4f} mm\n")

                # 使用真实的投影偏移量更新间隙（取消原随机游动，加上确定性的重力下坠偏移）
                sim_gaps = sim_gaps + float_a_correction + float_b_correction + gravity_offset_a + gravity_offset_b
            
            self.log.insert(tk.END, "-"*30 + "\n")
        # ============================================================

        # --- 原有统计逻辑（完全不动） ---
        mu = np.mean(sim_gaps)
        sigma = np.std(sim_gaps)
        lsl = self.inputs['min_gap'].get_value()
        usl = self.inputs['max_gap'].get_value()
        
        self.log.insert(tk.END, f"Mean Gap     : {mu:.4f} mm\n"
                        f"Std Dev (σ)  : {sigma:.4f} mm\n"
                        f"3σ Range     : {mu-3*sigma:.4f} ~ {mu+3*sigma:.4f} mm\n")
        
        fails_min = np.sum(sim_gaps < lsl)
        fails_max = np.sum(sim_gaps > usl)
        
        self.log.insert(tk.END, f"Fails (< {lsl}): {fails_min} ({(fails_min/N)*100:.2f}%)\n")
        self.log.insert(tk.END, f"Fails (> {usl}): {fails_max} ({(fails_max/N)*100:.2f}%)\n")
        
        if sigma > 0:
            cpl = (mu - lsl) / (3 * sigma)
            cpu = (usl - mu) / (3 * sigma)
            cpk = min(cpl, cpu)
            self.log.insert(tk.END, f"CPK          : {cpk:.3f}\n")

        # --- 新增: 轴向统计与判定 (Axial statistics)
        var_axial_pos = np.var(axial_pos) if 'axial_pos' in locals() else 0.0
        if 'raw_clear_a' in locals():
            fails_a = np.sum(raw_clear_a < 0)
            fails_b = np.sum(raw_clear_b < 0)
            mu_raw_a = np.mean(raw_clear_a)
            mu_raw_b = np.mean(raw_clear_b)
            self.log.insert(tk.END, "\n轴向检验 (Per-part axial raw clearance):\n")
            self.log.insert(tk.END, f"  Part A mean raw clearance: {mu_raw_a:.4f} mm, Interference: {fails_a} ({(fails_a/N)*100:.2f}%)\n")
            self.log.insert(tk.END, f"  Part B mean raw clearance: {mu_raw_b:.4f} mm, Interference: {fails_b} ({(fails_b/N)*100:.2f}%)\n")

        if 'axial_pos' in locals() and np.any(total_play > 0):
            mu_axpos = np.mean(axial_pos)
            sigma_axpos = np.std(axial_pos)
            self.log.insert(tk.END, "\n轴向位置 (Assembly axial position within play):\n")
            self.log.insert(tk.END, f"  Mean Position: {mu_axpos:.4f} mm\n")
            self.log.insert(tk.END, f"  Std Dev (σ)  : {sigma_axpos:.4f} mm\n")

        # ============================================================
        # [新增] 计算各公差贡献权重
        # ============================================================
        # 各分量的方差
        var_pos_a = np.var(dev_pos_a)
        var_pos_b = np.var(dev_pos_b)
        var_prof_a = np.var(dev_prof_a)
        var_prof_b = np.var(dev_prof_b)
        var_float_a = np.var(float_a)
        var_float_b = np.var(float_b)
        var_grav_a = np.var(gravity_offset_a) if self.gravity_enabled.get() else 0
        var_grav_b = np.var(gravity_offset_b) if self.gravity_enabled.get() else 0
        
        self.contribution_data = {
            'Position A': var_pos_a,
            'Position B': var_pos_b,
            'Profile A': var_prof_a,
            'Profile B': var_prof_b,
            'Float A': var_float_a,
            'Float B': var_float_b,
            'Axial Position': var_axial_pos,
        }
        if self.gravity_enabled.get():
            self.contribution_data['Gravity A'] = var_grav_a
            self.contribution_data['Gravity B'] = var_grav_b
        
        total_var = sum(self.contribution_data.values())
        
        self.log.insert(tk.END, "\n" + "="*40 + "\n")
        self.log.insert(tk.END, "📊 公差贡献权重 (Tolerance Contribution):\n")
        self.log.insert(tk.END, "-"*40 + "\n")
        
        for name, var_val in self.contribution_data.items():
            pct = (var_val / total_var * 100) if total_var > 0 else 0
            bar = "█" * int(pct / 2)
            self.log.insert(tk.END, f"  {name:15s}: {pct:6.1f}%  {bar}\n")
        
        self.log.insert(tk.END, f"  {'Total':15s}: 100.0%\n")
        self.log.insert(tk.END, "="*40 + "\n")

        # --- 原有绘图调用 + 新增权重柱状图 ---
        self.plot_hist_with_contribution(sim_gaps, mu, sigma, lsl, usl)

    # [修改] 原plot_hist保留，新增一个包含权重柱状图的版本
    def plot_hist(self, data, mu, sigma, lsl, usl):
        """原始绘图函数保留不动"""
        for w in self.plot_area.winfo_children(): w.destroy()
        fig = plt.Figure(figsize=(5,4), dpi=100)
        ax = fig.add_subplot(111)
        ax.hist(data, bins=100, density=True, alpha=0.7, color='#1f77b4')
        x = np.linspace(mu-4*sigma, mu+4*sigma, 200)
        y = (1/(sigma * np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mu)/sigma)**2)
        ax.plot(x, y, 'r-', lw=2)
        
        if lsl is not None: 
            ax.axvline(lsl, color='orange', linestyle='--', linewidth=2, 
                       label=f'LSL (Min: {lsl})')
        if usl is not None: 
            ax.axvline(usl, color='purple', linestyle='--', linewidth=2, 
                       label=f'USL (Max: {usl})')
            
        ax.set_title("间隙分布 (Gap Distribution)")
        ax.legend()
        canvas = FigureCanvasTkAgg(fig, self.plot_area)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=1)

    # [新增] 带权重柱状图的绘图
    def plot_hist_with_contribution(self, data, mu, sigma, lsl, usl):
        for w in self.plot_area.winfo_children(): w.destroy()
        
        # 判断是否有贡献数据
        has_contribution = hasattr(self, 'contribution_data') and self.contribution_data
        
        if has_contribution:
            fig = plt.Figure(figsize=(10, 4), dpi=100)
            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122)
        else:
            fig = plt.Figure(figsize=(5, 4), dpi=100)
            ax1 = fig.add_subplot(111)
            ax2 = None
        
        # 左图：原有正态分布直方图（完全保留原逻辑）
        ax1.hist(data, bins=100, density=True, alpha=0.7, color='#1f77b4')
        if sigma > 0:
            x = np.linspace(mu-4*sigma, mu+4*sigma, 200)
            y = (1/(sigma * np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mu)/sigma)**2)
            ax1.plot(x, y, 'r-', lw=2)
        
        if lsl is not None: 
            ax1.axvline(lsl, color='orange', linestyle='--', linewidth=2, 
                       label=f'LSL (Min: {lsl})')
        if usl is not None: 
            ax1.axvline(usl, color='purple', linestyle='--', linewidth=2, 
                       label=f'USL (Max: {usl})')
            
        ax1.set_title("间隙分布 (Gap Distribution)", fontsize=10, fontweight='bold')
        ax1.legend(fontsize=8)
        ax1.set_xlabel("Gap (mm)", fontsize=9)
        ax1.set_ylabel("Density", fontsize=9)
        
        # 右图：权重柱状图
        if ax2 is not None and has_contribution:
            total_var = sum(self.contribution_data.values())
            names = list(self.contribution_data.keys())
            percentages = [(v / total_var * 100) if total_var > 0 else 0 
                          for v in self.contribution_data.values()]
            
            colors = ['#2196F3', '#1565C0',   # Position A/B - 蓝色系
                      '#4CAF50', '#2E7D32',   # Profile A/B - 绿色系
                      '#FF9800', '#F57C00',   # Float A/B - 橙色系
                      '#F44336', '#C62828']   # Gravity A/B - 红色系
            bar_colors = colors[:len(names)]
            
            bars = ax2.barh(range(len(names)), percentages, color=bar_colors, 
                           edgecolor='white', linewidth=0.5, height=0.6)
            ax2.set_yticks(range(len(names)))
            ax2.set_yticklabels(names, fontsize=8)
            ax2.set_xlabel("Contribution (%)", fontsize=9)
            ax2.set_title("公差贡献权重 (Contribution %)", fontsize=10, fontweight='bold')
            ax2.set_xlim(0, max(percentages) * 1.3 if percentages else 100)
            ax2.invert_yaxis()
            
            # 在柱状图上标注百分比
            for bar, pct in zip(bars, percentages):
                ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                        f'{pct:.1f}%', va='center', fontsize=9, fontweight='bold')
            
            ax2.axvline(x=0, color='gray', linewidth=0.5)
            ax2.grid(axis='x', alpha=0.3)
        
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, self.plot_area)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=1)

    # =====================================================
    # 核心优化: 全新3D动画可视化
    # [修改] 增加滚轮缩放 + 中键拖动旋转
    # =====================================================
    def show_3d_animation(self):
        """全新3D动画 - 更直观的可视化"""
        if not self.worst_case_result:
            self.run_analysis()
        res = self.worst_case_result
        
        # --- 获取所有几何数据 ---
        ap1 = self.inputs['ap1'].get_values().copy()
        ap2 = self.inputs['ap2'].get_values().copy()
        bp1 = self.inputs['bp1'].get_values().copy()
        bp2 = self.inputs['bp2'].get_values().copy()
        fa1, fa2, ang_a_rng, dir_a, flip_a = self.inputs['a_rot'].get_config()
        fb1, fb2, ang_b_rng, dir_b, flip_b = self.inputs['b_rot'].get_config()
        if flip_a: ap1, ap2 = ap2, ap1
        if flip_b: bp1, bp2 = bp2, bp1

        # --- 创建窗口 ---
        win = tk.Toplevel(self.root)
        win.title("3D Rotation Fit Visualization")
        win.geometry("1100x800")
        
        # 顶部控制栏
        ctrl_frame = ttk.Frame(win)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 播放控制
        self.anim_playing = True
        self.anim_speed = 1.0
        self.current_frame = [0]
        
        play_btn = ttk.Button(ctrl_frame, text="⏸ Pause", width=10)
        play_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(ctrl_frame, text="Speed:").pack(side=tk.LEFT, padx=(15,2))
        speed_var = tk.DoubleVar(value=1.0)
        speed_scale = ttk.Scale(ctrl_frame, from_=0.1, to=3.0, variable=speed_var, 
                                orient=tk.HORIZONTAL, length=120)
        speed_scale.pack(side=tk.LEFT, padx=5)
        speed_label = ttk.Label(ctrl_frame, text="1.0x")
        speed_label.pack(side=tk.LEFT)
        
        # 帧滑块
        ttk.Label(ctrl_frame, text="  Frame:").pack(side=tk.LEFT, padx=(15,2))
        frame_var = tk.IntVar(value=0)
        total_anim_steps = 60
        frame_scale = ttk.Scale(ctrl_frame, from_=0, to=total_anim_steps-1, 
                                variable=frame_var, orient=tk.HORIZONTAL, length=200)
        frame_scale.pack(side=tk.LEFT, padx=5)
        frame_label = ttk.Label(ctrl_frame, text="0/59")
        frame_label.pack(side=tk.LEFT)
        
        # 视角预设按钮
        ttk.Label(ctrl_frame, text="  View:").pack(side=tk.LEFT, padx=(15,2))
        
        # 信息面板
        info_frame = ttk.Frame(win)
        info_frame.pack(fill=tk.X, padx=10)
        
        info_text = tk.StringVar(value="Ready...")
        info_label = ttk.Label(info_frame, textvariable=info_text, 
                               font=("Consolas", 11), foreground="#006600",
                               background="#f0fff0", relief="groove", padding=5)
        info_label.pack(fill=tk.X)
        
        # 操作提示
        hint_label = ttk.Label(info_frame, 
                               text="🖱 滚轮:缩放 | 中键+拖动:旋转 | 右键+拖动:平移 "
                                    "(Scroll:Zoom | MidBtn+Drag:Rotate | RightBtn+Drag:Pan)",
                               font=("Arial", 8), foreground="#888")
        hint_label.pack(fill=tk.X)
        
        # --- Matplotlib Figure ---
        fig = plt.Figure(figsize=(11, 7), dpi=100, facecolor='#f8f8f8')
        gs = fig.add_gridspec(2, 3, width_ratios=[3, 1, 1], height_ratios=[3, 1],
                              hspace=0.3, wspace=0.3)
        
        ax3d = fig.add_subplot(gs[0, 0], projection='3d')
        ax_gap = fig.add_subplot(gs[1, :])
        ax_topA = fig.add_subplot(gs[0, 1])
        ax_topB = fig.add_subplot(gs[0, 2])
        
        canvas = FigureCanvasTkAgg(fig, win)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, win)
        toolbar.update()

        # ============================================================
        # [新增] 自定义鼠标交互：滚轮缩放 + 中键旋转 + 右键平移
        # ============================================================
        view_state = {
            'elev': 30.0, 'azim': -60.0,
            'zoom': 1.0,
            'dragging': False,
            'last_x': 0, 'last_y': 0,
            'drag_button': None,  # 'middle' or 'right'
            'pan_x': 0, 'pan_y': 0,
        }
        
        def on_scroll(event):
            """滚轮缩放"""
            if event.inaxes != ax3d:
                return
            if event.button == 'up':
                view_state['zoom'] *= 0.9
            elif event.button == 'down':
                view_state['zoom'] *= 1.1
            view_state['zoom'] = max(0.2, min(5.0, view_state['zoom']))
            apply_view()
            render_frame(self.current_frame[0])
        
        def on_press(event):
            """鼠标按下"""
            if event.inaxes != ax3d:
                return
            if event.button == 2:  # 中键
                view_state['dragging'] = True
                view_state['drag_button'] = 'middle'
                view_state['last_x'] = event.x
                view_state['last_y'] = event.y
            elif event.button == 3:  # 右键
                view_state['dragging'] = True
                view_state['drag_button'] = 'right'
                view_state['last_x'] = event.x
                view_state['last_y'] = event.y
        
        def on_release(event):
            """鼠标释放"""
            view_state['dragging'] = False
            view_state['drag_button'] = None
        
        def on_motion(event):
            """鼠标拖动"""
            if not view_state['dragging']:
                return
            if event.x is None or event.y is None:
                return
            
            dx = event.x - view_state['last_x']
            dy = event.y - view_state['last_y']
            view_state['last_x'] = event.x
            view_state['last_y'] = event.y
            
            if view_state['drag_button'] == 'middle':
                # 中键拖动：旋转
                view_state['azim'] += dx * 0.5
                view_state['elev'] = max(-90, min(90, view_state['elev'] - dy * 0.5))
                apply_view()
                render_frame(self.current_frame[0])
            elif view_state['drag_button'] == 'right':
                # 右键拖动：平移（调整坐标范围）
                shift_scale = max_range * 0.005 * view_state['zoom']
                view_state['pan_x'] += dx * shift_scale
                view_state['pan_y'] -= dy * shift_scale
                apply_view()
                render_frame(self.current_frame[0])
        
        def apply_view():
            """应用视角和缩放"""
            ax3d.view_init(elev=view_state['elev'], azim=view_state['azim'])
            z = view_state['zoom']
            px = view_state['pan_x']
            py = view_state['pan_y']
            ax3d.set_xlim(center[0] - max_range*z + px, center[0] + max_range*z + px)
            ax3d.set_ylim(center[1] - max_range*z + py, center[1] + max_range*z + py)
            ax3d.set_zlim(center[2] - max_range*z, center[2] + max_range*z)
        
        # 连接事件（禁用matplotlib默认的3D旋转以避免冲突）
        # 先断开默认的鼠标事件
        if hasattr(ax3d, 'mouse_init'):
            ax3d.disable_mouse_rotation()
        else:
            # 对于某些matplotlib版本
            try:
                ax3d.disable_mouse_rotation()
            except:
                pass
        
        fig.canvas.mpl_connect('scroll_event', on_scroll)
        fig.canvas.mpl_connect('button_press_event', on_press)
        fig.canvas.mpl_connect('button_release_event', on_release)
        fig.canvas.mpl_connect('motion_notify_event', on_motion)

        # --- 预计算所有帧 ---
        steps = total_anim_steps
        t_a = np.linspace(0, res['ang_a'], steps)
        t_b = np.linspace(0, res['ang_b'], steps)
        
        frames_data = []
        gap_history = []
        
        for i in range(steps):
            ra = get_rotation_matrix(ap1, ap2, t_a[i])
            rb = get_rotation_matrix(bp1, bp2, t_b[i])
            sa1, sa2 = ra(fa1), ra(fa2)
            sb1, sb2 = rb(fb1), rb(fb2)
            d, pa, pb = closest_distance_segment_to_segment(sa1, sa2, sb1, sb2)
            gap_history.append(d)
            frames_data.append({
                'sa1': sa1, 'sa2': sa2,
                'sb1': sb1, 'sb2': sb2,
                'pa': pa, 'pb': pb,
                'd': d,
                'ang_a': t_a[i], 'ang_b': t_b[i]
            })
        
        # 预计算扫掠面
        sweep_a_X, sweep_a_Y, sweep_a_Z = generate_swept_surface(
            ap1, ap2, fa1, fa2, 0, res['ang_a'], n_angle=30, n_seg=8)
        sweep_b_X, sweep_b_Y, sweep_b_Z = generate_swept_surface(
            bp1, bp2, fb1, fb2, 0, res['ang_b'], n_angle=30, n_seg=8)
        
        # 预计算端点弧线轨迹
        arc_a1 = generate_arc_points(ap1, ap2, fa1, 0, res['ang_a'], 50)
        arc_a2 = generate_arc_points(ap1, ap2, fa2, 0, res['ang_a'], 50)
        arc_b1 = generate_arc_points(bp1, bp2, fb1, 0, res['ang_b'], 50)
        arc_b2 = generate_arc_points(bp1, bp2, fb2, 0, res['ang_b'], 50)
        
        # --- 设置3D坐标范围 ---
        all_pts = np.vstack([fa1, fa2, fb1, fb2, ap1, ap2, bp1, bp2])
        for fd in frames_data:
            all_pts = np.vstack([all_pts, fd['sa1'], fd['sa2'], fd['sb1'], fd['sb2']])
        
        center = np.mean(all_pts, axis=0)
        max_range = np.max(np.ptp(all_pts, axis=0)) * 0.7
        if max_range < 1: max_range = 5
        
        def setup_3d_axes():
            z = view_state['zoom']
            px = view_state['pan_x']
            py = view_state['pan_y']
            ax3d.set_xlim(center[0]-max_range*z + px, center[0]+max_range*z + px)
            ax3d.set_ylim(center[1]-max_range*z + py, center[1]+max_range*z + py)
            ax3d.set_zlim(center[2]-max_range*z, center[2]+max_range*z)
            ax3d.set_xlabel('X', fontsize=8)
            ax3d.set_ylabel('Y', fontsize=8)
            ax3d.set_zlabel('Z', fontsize=8)
            ax3d.tick_params(labelsize=7)
            ax3d.view_init(elev=view_state['elev'], azim=view_state['azim'])
        
        # --- 间隙曲线图设置 ---
        ax_gap.set_xlabel("Frame", fontsize=9)
        ax_gap.set_ylabel("Gap (mm)", fontsize=9)
        ax_gap.set_title("Gap vs. Frame", fontsize=10, fontweight='bold')
        ax_gap.plot(range(steps), gap_history, 'b-', alpha=0.3, linewidth=1, label='Gap curve')
        ax_gap.axhline(y=self.inputs['min_gap'].get_value(), color='orange', 
                       linestyle='--', alpha=0.7, label='Min limit')
        ax_gap.axhline(y=self.inputs['max_gap'].get_value(), color='purple', 
                       linestyle='--', alpha=0.7, label='Max limit')
        gap_marker, = ax_gap.plot([], [], 'ro', markersize=10, zorder=5)
        gap_fill_line, = ax_gap.plot([], [], 'b-', linewidth=2)
        ax_gap.legend(fontsize=7, loc='upper right')
        ax_gap.grid(True, alpha=0.3)
        
        # --- 2D 投影视图设置 ---
        for axx, title in [(ax_topA, "Part A (top view)"), (ax_topB, "Part B (top view)")]:
            axx.set_title(title, fontsize=9, fontweight='bold')
            axx.set_aspect('equal')
            axx.grid(True, alpha=0.3)
            axx.tick_params(labelsize=7)

        # 颜色映射
        gap_cmap = plt.cm.RdYlGn
        gap_min_val = min(gap_history) * 0.8
        gap_max_val = max(gap_history) * 1.2
        if gap_max_val - gap_min_val < 0.01:
            gap_max_val = gap_min_val + 1
        gap_norm = plt.Normalize(gap_min_val, gap_max_val)

        # =========== 渲染函数 ===========
        def render_frame(idx):
            if idx >= len(frames_data):
                idx = len(frames_data) - 1
            f = frames_data[idx]
            
            # --- 清除3D ---
            ax3d.cla()
            setup_3d_axes()
            ax3d.set_title(f"3D View  |  Frame {idx}/{steps-1}", fontsize=10, fontweight='bold')
            
            # 1) 绘制旋转轴（延长显示）
            axis_ext = 3.0
            a_dir = normalize(ap2 - ap1)
            b_dir = normalize(bp2 - bp1)
            ax3d.plot(*zip(ap1 - a_dir*axis_ext, ap2 + a_dir*axis_ext), 
                      color='#4444FF', linestyle='-.', alpha=0.4, linewidth=1.5, label='Axis A')
            ax3d.plot(*zip(bp1 - b_dir*axis_ext, bp2 + b_dir*axis_ext), 
                      color='#FF4444', linestyle='-.', alpha=0.4, linewidth=1.5, label='Axis B')
            
            # 轴心标记点
            ax3d.scatter(*ap1, color='blue', s=30, marker='^', zorder=5)
            ax3d.scatter(*bp1, color='red', s=30, marker='^', zorder=5)
            
            # 2) 绘制扫掠曲面（半透明）
            ax3d.plot_surface(sweep_a_X, sweep_a_Y, sweep_a_Z, 
                              alpha=0.08, color='#6688FF', shade=False)
            ax3d.plot_surface(sweep_b_X, sweep_b_Y, sweep_b_Z, 
                              alpha=0.08, color='#FF6666', shade=False)
            
            # 3) 绘制弧线轨迹
            if len(arc_a1) > 1:
                ax3d.plot(arc_a1[:,0], arc_a1[:,1], arc_a1[:,2], 
                          'b--', alpha=0.25, linewidth=0.8)
                ax3d.plot(arc_a2[:,0], arc_a2[:,1], arc_a2[:,2], 
                          'b--', alpha=0.25, linewidth=0.8)
            if len(arc_b1) > 1:
                ax3d.plot(arc_b1[:,0], arc_b1[:,1], arc_b1[:,2], 
                          'r--', alpha=0.25, linewidth=0.8)
                ax3d.plot(arc_b2[:,0], arc_b2[:,1], arc_b2[:,2], 
                          'r--', alpha=0.25, linewidth=0.8)
            
            # 4) 绘制初始位置（Ghost / 幽灵线）
            ax3d.plot([fa1[0], fa2[0]], [fa1[1], fa2[1]], [fa1[2], fa2[2]], 
                      color='#8888FF', linewidth=1.5, alpha=0.3, linestyle=':')
            ax3d.plot([fb1[0], fb2[0]], [fb1[1], fb2[1]], [fb1[2], fb2[2]], 
                      color='#FF8888', linewidth=1.5, alpha=0.3, linestyle=':')
            
            # 5) 绘制当前线段（粗线+端点球）
            gap_color = gap_cmap(gap_norm(f['d']))
            
            ax3d.plot([f['sa1'][0], f['sa2'][0]], 
                      [f['sa1'][1], f['sa2'][1]], 
                      [f['sa1'][2], f['sa2'][2]], 
                      color='#2244CC', linewidth=5, solid_capstyle='round', zorder=10)
            ax3d.scatter(*f['sa1'], color='#2244CC', s=60, edgecolor='white', 
                         linewidth=0.5, zorder=11)
            ax3d.scatter(*f['sa2'], color='#2244CC', s=60, edgecolor='white', 
                         linewidth=0.5, zorder=11)
            
            ax3d.plot([f['sb1'][0], f['sb2'][0]], 
                      [f['sb1'][1], f['sb2'][1]], 
                      [f['sb1'][2], f['sb2'][2]], 
                      color='#CC2222', linewidth=5, solid_capstyle='round', zorder=10)
            ax3d.scatter(*f['sb1'], color='#CC2222', s=60, edgecolor='white', 
                         linewidth=0.5, zorder=11)
            ax3d.scatter(*f['sb2'], color='#CC2222', s=60, edgecolor='white', 
                         linewidth=0.5, zorder=11)
            
            # 6) 绘制最短距离连线
            ax3d.plot([f['pa'][0], f['pb'][0]], 
                      [f['pa'][1], f['pb'][1]], 
                      [f['pa'][2], f['pb'][2]], 
                      color=gap_color, linewidth=3, linestyle='-', zorder=12, alpha=0.9)
            
            mid = (f['pa'] + f['pb']) / 2
            ax3d.scatter(*mid, color=gap_color, s=100, marker='d', 
                         edgecolor='black', linewidth=0.5, zorder=13)
            ax3d.text(mid[0], mid[1], mid[2] + max_range*0.08, 
                      f"{f['d']:.3f}mm", fontsize=9, fontweight='bold',
                      color='black', ha='center',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor=gap_color, 
                                alpha=0.8, edgecolor='gray'))
            
            # 7) 最近点标记
            ax3d.scatter(*f['pa'], color='yellow', s=40, marker='*', 
                         edgecolor='black', linewidth=0.5, zorder=14)
            ax3d.scatter(*f['pb'], color='yellow', s=40, marker='*', 
                         edgecolor='black', linewidth=0.5, zorder=14)
            
            ax3d.legend(fontsize=7, loc='upper left')
            
            # --- 更新间隙曲线 ---
            gap_marker.set_data([idx], [f['d']])
            gap_fill_line.set_data(range(idx+1), gap_history[:idx+1])
            
            # --- 更新2D投影 ---
            ax_topA.cla()
            ax_topA.set_title(f"Part A  θ={f['ang_a']:.2f}°", fontsize=9, fontweight='bold')
            ax_topA.set_aspect('equal')
            ax_topA.grid(True, alpha=0.3)
            ax_topA.tick_params(labelsize=7)
            ax_topA.plot([fa1[0], fa2[0]], [fa1[1], fa2[1]], 
                         'b--', alpha=0.3, linewidth=1, label='Initial')
            ax_topA.plot([f['sa1'][0], f['sa2'][0]], [f['sa1'][1], f['sa2'][1]], 
                         'b-', linewidth=3, label='Current')
            ax_topA.plot(*f['sa1'][:2], 'bo', markersize=6)
            ax_topA.plot(*f['sa2'][:2], 'bs', markersize=6)
            if len(arc_a1) > 1:
                ax_topA.plot(arc_a1[:,0], arc_a1[:,1], 'b:', alpha=0.3, linewidth=0.7)
                ax_topA.plot(arc_a2[:,0], arc_a2[:,1], 'b:', alpha=0.3, linewidth=0.7)
            ax_topA.plot(ap1[0], ap1[1], 'k+', markersize=10, markeredgewidth=2)
            ax_topA.legend(fontsize=6)
            
            ax_topB.cla()
            ax_topB.set_title(f"Part B  θ={f['ang_b']:.2f}°", fontsize=9, fontweight='bold')
            ax_topB.set_aspect('equal')
            ax_topB.grid(True, alpha=0.3)
            ax_topB.tick_params(labelsize=7)
            ax_topB.plot([fb1[0], fb2[0]], [fb1[1], fb2[1]], 
                         'r--', alpha=0.3, linewidth=1, label='Initial')
            ax_topB.plot([f['sb1'][0], f['sb2'][0]], [f['sb1'][1], f['sb2'][1]], 
                         'r-', linewidth=3, label='Current')
            ax_topB.plot(*f['sb1'][:2], 'ro', markersize=6)
            ax_topB.plot(*f['sb2'][:2], 'rs', markersize=6)
            if len(arc_b1) > 1:
                ax_topB.plot(arc_b1[:,0], arc_b1[:,1], 'r:', alpha=0.3, linewidth=0.7)
                ax_topB.plot(arc_b2[:,0], arc_b2[:,1], 'r:', alpha=0.3, linewidth=0.7)
            ax_topB.plot(bp1[0], bp1[1], 'k+', markersize=10, markeredgewidth=2)
            ax_topB.legend(fontsize=6)
            
            # --- 更新信息 ---
            gap_status = "✅ OK" if (self.inputs['min_gap'].get_value() <= f['d'] 
                                     <= self.inputs['max_gap'].get_value()) else "❌ NG"
            info_text.set(
                f"Frame {idx:3d}/{steps-1}  |  "
                f"θA = {f['ang_a']:+7.2f}°  |  θB = {f['ang_b']:+7.2f}°  |  "
                f"Gap = {f['d']:.4f} mm  {gap_status}  |  "
                f"Min gap in sweep = {min(gap_history):.4f} mm"
            )
            frame_label.config(text=f"{idx}/{steps-1}")
            
            canvas.draw_idle()
        
        # =========== 动画控制 ===========
        def toggle_play():
            self.anim_playing = not self.anim_playing
            play_btn.config(text="▶ Play" if not self.anim_playing else "⏸ Pause")
        
        play_btn.config(command=toggle_play)
        
        def on_frame_change(val):
            if not self.anim_playing:
                idx = int(float(val))
                self.current_frame[0] = idx
                render_frame(idx)
        
        frame_scale.config(command=on_frame_change)
        
        def set_view(elev, azim):
            view_state['elev'] = elev
            view_state['azim'] = azim
            render_frame(self.current_frame[0])
        
        ttk.Button(ctrl_frame, text="Front", width=6, 
                   command=lambda: set_view(0, 0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl_frame, text="Top", width=6, 
                   command=lambda: set_view(90, 0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl_frame, text="Side", width=6, 
                   command=lambda: set_view(0, 90)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl_frame, text="Iso", width=6, 
                   command=lambda: set_view(30, -60)).pack(side=tk.LEFT, padx=2)

        # =========== 定时动画循环 ===========
        def animation_step():
            if not win.winfo_exists():
                return
            if self.anim_playing:
                idx = self.current_frame[0]
                render_frame(idx)
                
                spd = speed_var.get()
                speed_label.config(text=f"{spd:.1f}x")
                next_idx = idx + max(1, int(spd))
                if next_idx >= steps:
                    next_idx = 0
                
                self.current_frame[0] = next_idx
                frame_var.set(next_idx)
                
                interval = max(30, int(150 / spd))
                win.after(interval, animation_step)
            else:
                win.after(100, animation_step)
        
        # 初始渲染
        render_frame(0)
        win.after(500, animation_step)


# ==========================================
# 4. 程序入口
# ==========================================

if __name__ == "__main__":
    root = tk.Tk()
    
    def start_main_app():
        app = ToleranceAnalysisApp(root)
    
    splash = SplashScreen(root, start_main_app)
    root.mainloop()