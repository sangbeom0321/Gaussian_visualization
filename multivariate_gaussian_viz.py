import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.stats import multivariate_normal
from PIL import Image
import os

# 초기 파라미터 설정
init_mu_x = 0.0
init_mu_y = 0.0
init_sigma_x = 1.0
init_sigma_y = 1.0
init_rho = 0.0  # 상관계수
init_cov_xy = 0.0  # 공분산 XY
init_identity_scale = 1.0  # Identity matrix 스케일 값

# 함수 정의 (간단하게 2x)
def func_mean_x(x):
    return 2.0 * x

def func_mean_y(x):
    return 2.0 * x

def func_scale(x):
    return 500.0 * x

# 함수 입력값 (x값) - 평균 X와 분산(스케일)을 따로 제어
init_x_mean = 0.0  # 평균 X 함수의 입력값
init_x_scale = 0.0  # 분산(스케일) 함수의 입력값
init_alpha_bar = 0.5  # Diffusion의 alpha_bar (0=완전 노이즈, 1=원본)


# Identity matrix 모드 플래그
identity_mode = False

# 그리드 생성
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x, y)
pos = np.dstack((X, Y))

# 공분산 행렬 계산 함수
def get_covariance_matrix(sigma_x, sigma_y, rho, cov_xy=None):
    if cov_xy is not None:
        # 공분산 XY를 직접 사용
        cov = np.array([[sigma_x**2, cov_xy],
                        [cov_xy, sigma_y**2]])
    else:
        # 상관계수로 계산
        cov = np.array([[sigma_x**2, rho * sigma_x * sigma_y],
                        [rho * sigma_x * sigma_y, sigma_y**2]])
    return cov

# 초기 분포 생성 (함수를 통해 계산된 평균 사용)
init_mu_x_calc = func_mean_x(init_x_mean)
init_mu_y_calc = func_mean_y(init_x_mean)
cov = get_covariance_matrix(init_sigma_x, init_sigma_y, init_rho, init_cov_xy)
rv = multivariate_normal([init_mu_x_calc, init_mu_y_calc], cov)
Z = rv.pdf(pos)

# 이미지 로드
image_path = os.path.join('assets', 'c__Users_daniel_Downloads_example_512_768.png')
if not os.path.exists(image_path):
    # 상대 경로로도 시도
    image_path = 'example_512_768.png'
if not os.path.exists(image_path):
    # 현재 디렉토리에서 시도
    image_path = os.path.join(os.path.dirname(__file__), 'example_512_768.png')
if not os.path.exists(image_path):
    # Downloads 폴더에서 시도
    downloads_path = os.path.join(os.path.expanduser('~'), 'Downloads', 'example_512_768.png')
    if os.path.exists(downloads_path):
        image_path = downloads_path

try:
    original_image = np.array(Image.open(image_path))
    if len(original_image.shape) == 3:
        image_height, image_width, channels = original_image.shape
        if channels == 4:
            # RGBA 이미지 -> RGB로 변환
            original_image = original_image[:, :, :3]
        elif channels == 1:
            # Grayscale 이미지 -> RGB로 변환
            original_image = np.stack([original_image[:, :, 0]] * 3, axis=-1)
    else:
        # Grayscale 이미지 (2D)
        image_height, image_width = original_image.shape
        original_image = np.stack([original_image] * 3, axis=-1)
except Exception as e:
    # 이미지가 없으면 더미 이미지 생성
    print(f"Image loading error: {e}")
    image_height, image_width = 512, 768
    original_image = np.random.randint(0, 255, (image_height, image_width, 3), dtype=np.uint8)

# 플롯 설정 - 3개의 subplot (왼쪽: 가우시안 분포, 오른쪽 위: 노이즈 이미지, 오른쪽 아래: 픽셀 분포 히스토그램)
fig = plt.figure(figsize=(18, 10))
ax = plt.subplot(2, 2, 1)  # 왼쪽 위: 가우시안 분포
ax_img = plt.subplot(2, 2, 2)  # 오른쪽 위: 노이즈 이미지
ax_hist = plt.subplot(2, 2, 4)  # 오른쪽 아래: 픽셀 분포 히스토그램
plt.subplots_adjust(left=0.08, right=0.95, bottom=0.40, top=0.95, wspace=0.3, hspace=0.3)

# 등고선 플롯
contour = ax.contourf(X, Y, Z, levels=50, cmap='viridis')
ax.set_xlabel('X', fontsize=12)
ax.set_ylabel('Y', fontsize=12)
ax.set_title('Multivariate Gaussian Distribution (2D)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

# 컬러바 추가
plt.colorbar(contour, ax=ax, label='Probability Density')

# 공분산 행렬 텍스트 표시용 (초기)
cov_text = ax.text(0.02, 0.98, f'Covariance Matrix:\n{cov[0,0]:.3f}  {cov[0,1]:.3f}\n{cov[1,0]:.3f}  {cov[1,1]:.3f}',
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 버튼 위치 설정
ax_button = plt.axes([0.02, 0.40, 0.12, 0.04])

# 슬라이더 위치 설정
# 평균 X와 분산(스케일)을 따로 제어하는 슬라이더
ax_x_mean = plt.axes([0.15, 0.30, 0.7, 0.03])  # 평균 X 함수의 입력값
ax_x_scale = plt.axes([0.15, 0.25, 0.7, 0.03])  # 분산(스케일) 함수의 입력값
ax_alpha_bar = plt.axes([0.15, 0.20, 0.7, 0.03])  # Diffusion alpha_bar
# 공분산 관련 슬라이더 (Free 모드에서만 사용)
ax_sigma_x = plt.axes([0.15, 0.20, 0.7, 0.03])
ax_sigma_y = plt.axes([0.15, 0.15, 0.7, 0.03])
ax_rho = plt.axes([0.15, 0.10, 0.7, 0.03])
ax_cov_xy = plt.axes([0.15, 0.05, 0.7, 0.03])
# 직접 조절 슬라이더는 사용하지 않음 (함수로 대체)
ax_mu_x = None
ax_mu_y = None
ax_x_mu_x = None
ax_x_mu_y = None

# 버튼 생성
button_toggle = Button(ax_button, 'Free Mode', color='lightblue', hovercolor='lightcyan')

# 슬라이더 생성
# 평균 X와 분산(스케일)을 따로 제어하는 슬라이더
slider_x_mean = Slider(ax_x_mean, 'x for Mean X (f(x)=2x)', -3.0, 3.0, valinit=init_x_mean, valstep=0.05)
slider_x_scale = Slider(ax_x_scale, 'x for Scale (f(x)=500x)', -3.0, 3.0, valinit=init_x_scale, valstep=0.05)
slider_alpha_bar = Slider(ax_alpha_bar, 'Alpha_bar (Diffusion: 0=noise, 1=original)', 0.0, 1.0, valinit=init_alpha_bar, valstep=0.01)

# 공분산 관련 슬라이더 (Free 모드에서만 사용)
slider_sigma_x = Slider(ax_sigma_x, 'Std Dev X (σx)', 0.1, 3.0, valinit=init_sigma_x, valstep=0.1)
slider_sigma_y = Slider(ax_sigma_y, 'Std Dev Y (σy)', 0.1, 3.0, valinit=init_sigma_y, valstep=0.1)
slider_rho = Slider(ax_rho, 'Correlation (ρ)', -0.99, 0.99, valinit=init_rho, valstep=0.01)
slider_cov_xy = Slider(ax_cov_xy, 'Covariance XY (σxy)', -3.0, 3.0, valinit=init_cov_xy, valstep=0.1)
# 직접 조절 슬라이더는 생성하지 않음
slider_mu_x = None
slider_mu_y = None
slider_x_mu_x = None
slider_x_mu_y = None

# 업데이트 중 플래그 (무한 루프 방지)
updating = False

# 모드 전환 함수
def toggle_mode(event):
    global identity_mode
    
    identity_mode = not identity_mode
    
    if identity_mode:
        # Identity matrix 모드로 전환
        button_toggle.label.set_text('Identity Mode')
        button_toggle.color = 'lightgreen'
        
        # x 슬라이더 표시 (평균 X와 분산 모두 제어)
        ax_x_mean.set_visible(True)
        slider_x_mean.ax.set_visible(True)
        ax_x_scale.set_visible(True)
        slider_x_scale.ax.set_visible(True)
        ax_alpha_bar.set_visible(True)
        slider_alpha_bar.ax.set_visible(True)
        
        # 공분산 관련 슬라이더 숨김
        ax_sigma_x.set_visible(False)
        slider_sigma_x.ax.set_visible(False)
        ax_sigma_y.set_visible(False)
        slider_sigma_y.ax.set_visible(False)
        ax_rho.set_visible(False)
        slider_rho.ax.set_visible(False)
        ax_cov_xy.set_visible(False)
        slider_cov_xy.ax.set_visible(False)
    else:
        # 자유 모드로 전환
        button_toggle.label.set_text('Free Mode')
        button_toggle.color = 'lightblue'
        
        # x 슬라이더 표시 (평균 X만 제어, 분산은 공분산 슬라이더로)
        ax_x_mean.set_visible(True)
        slider_x_mean.ax.set_visible(True)
        ax_x_scale.set_visible(False)
        slider_x_scale.ax.set_visible(False)
        ax_alpha_bar.set_visible(True)
        slider_alpha_bar.ax.set_visible(True)
        
        # 공분산 관련 슬라이더 표시
        ax_sigma_x.set_visible(True)
        slider_sigma_x.ax.set_visible(True)
        ax_sigma_y.set_visible(True)
        slider_sigma_y.ax.set_visible(True)
        ax_rho.set_visible(True)
        slider_rho.ax.set_visible(True)
        ax_cov_xy.set_visible(True)
        slider_cov_xy.ax.set_visible(True)
    
    # 플롯 업데이트
    update(None)

# 업데이트 함수
def update(val):
    global updating, identity_mode
    if updating:
        return
    
    # 평균 X와 분산(스케일)을 따로 계산
    x_mean = slider_x_mean.val
    mu_x = func_mean_x(x_mean)  # Mean X = 2 * x_mean
    mu_y = func_mean_y(x_mean)  # Mean Y = 2 * x_mean (평균 X와 동일한 x 사용)
    
    if identity_mode:
        # Identity matrix 모드: 스케일은 별도의 x값으로 계산
        x_scale = slider_x_scale.val
        identity_scale = func_scale(x_scale)  # Scale = 2 * x_scale
        
        # 공분산 행렬 = k * I
        cov = identity_scale * np.eye(2)  # [[k, 0], [0, k]]
    else:
        # 자유 모드: 공분산 행렬 조절 가능
        sigma_x = slider_sigma_x.val
        sigma_y = slider_sigma_y.val
        
        # 어떤 슬라이더가 변경되었는지 확인
        if val == slider_rho:
            # 상관계수가 변경된 경우
            updating = True
            rho = slider_rho.val
            cov_xy = rho * sigma_x * sigma_y
            slider_cov_xy.set_val(cov_xy)
            updating = False
        elif val == slider_cov_xy:
            # 공분산 XY가 변경된 경우
            updating = True
            cov_xy = slider_cov_xy.val
            # 상관계수 계산 (단, sigma_x * sigma_y가 0이 아닐 때)
            if sigma_x * sigma_y > 0:
                rho = cov_xy / (sigma_x * sigma_y)
                # 상관계수 범위 제한
                rho = np.clip(rho, -0.99, 0.99)
                slider_rho.set_val(rho)
            updating = False
        
        # 현재 값 가져오기
        sigma_x = slider_sigma_x.val
        sigma_y = slider_sigma_y.val
        rho = slider_rho.val
        cov_xy = slider_cov_xy.val
        
        # 공분산 행렬 업데이트
        # cov_xy와 rho가 일치하도록 조정
        expected_cov_xy = rho * sigma_x * sigma_y
        if abs(cov_xy - expected_cov_xy) > 0.01:
            # cov_xy가 rho와 일치하지 않으면 rho를 재계산
            if sigma_x * sigma_y > 0:
                rho = cov_xy / (sigma_x * sigma_y)
                rho = np.clip(rho, -0.99, 0.99)
                updating = True
                slider_rho.set_val(rho)
                updating = False
        
        # 상관계수로 공분산 행렬 계산 (항상 유효한 행렬 보장)
        rho = slider_rho.val
        rho = np.clip(rho, -0.99, 0.99)
        cov = get_covariance_matrix(sigma_x, sigma_y, rho, None)
        
        # 공분산 행렬이 대칭인지 확인하고 수정
        cov = (cov + cov.T) / 2
        
        # 양정치 행렬 확인 및 수정
        det = cov[0,0] * cov[1,1] - cov[0,1]**2
        if det <= 0:
            # 행렬식이 0 이하이면 상관계수를 조정
            max_rho = np.sqrt(1 - 1e-6)  # 수치적 안정성을 위해 약간의 여유
            rho = np.clip(rho, -max_rho, max_rho)
            cov = get_covariance_matrix(sigma_x, sigma_y, rho, None)
            cov = (cov + cov.T) / 2
        
        # cov_xy 슬라이더 값 업데이트
        updating = True
        slider_cov_xy.set_val(cov[0,1])
        updating = False
    
    # 공분산 행렬 최종 검증 및 수정
    cov = np.array(cov, dtype=float)
    cov = (cov + cov.T) / 2  # 대칭 보장
    
    # 양정치 행렬 보장
    eigenvals = np.linalg.eigvals(cov)
    if np.any(eigenvals <= 0):
        # 고유값이 0 이하이면 조정
        min_eigenval = np.min(eigenvals)
        if min_eigenval <= 0:
            # 작은 양수 값을 추가하여 양정치 보장
            cov = cov + np.eye(2) * (abs(min_eigenval) + 1e-6)
    
    # 행렬식 확인
    det = np.linalg.det(cov)
    if det <= 0:
        # 행렬식이 0 이하이면 Identity matrix 사용
        cov = np.eye(2)
    
    try:
        rv = multivariate_normal([mu_x, mu_y], cov, allow_singular=False)
    except:
        # 오류 발생 시 Identity matrix 사용
        cov = np.eye(2)
        rv = multivariate_normal([mu_x, mu_y], cov, allow_singular=False)
    Z = rv.pdf(pos)
    
    # 플롯 업데이트
    ax.clear()
    contour = ax.contourf(X, Y, Z, levels=50, cmap='viridis')
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    
    if identity_mode:
        title = 'Multivariate Gaussian Distribution (2D) - Identity Covariance'
        box_color = 'lightblue'
    else:
        title = 'Multivariate Gaussian Distribution (2D)'
        box_color = 'wheat'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    
    # 평균 위치 표시
    ax.plot(mu_x, mu_y, 'r*', markersize=15, label=f'Mean: ({mu_x:.2f}, {mu_y:.2f})')
    ax.legend(loc='upper right')
    
    # Diffusion 모델 원리에 맞는 노이즈 생성
    # 원본 이미지를 0-1 범위로 정규화
    original_normalized = original_image.astype(float) / 255.0
    
    # Diffusion 수식: x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * epsilon
    # epsilon은 표준 가우시안 노이즈 (평균 0, 표준편차 1)
    alpha_bar = slider_alpha_bar.val
    
    # 표준 가우시안 노이즈 생성 (모든 픽셀에 동일하게 적용)
    np.random.seed(int(alpha_bar * 1000))  # alpha_bar에 따라 다른 노이즈 패턴
    epsilon = np.random.normal(0, 1, (image_height, image_width, 3))
    
    # Diffusion 수식 적용
    noisy_image_normalized = np.sqrt(alpha_bar) * original_normalized + np.sqrt(1 - alpha_bar) * epsilon
    
    # 값이 0-1 범위를 벗어나지 않도록 클리핑
    noisy_image_normalized = np.clip(noisy_image_normalized, 0, 1)
    
    # 오른쪽 subplot에 정규화된 노이즈 이미지 표시
    ax_img.clear()
    ax_img.imshow(noisy_image_normalized)
    ax_img.set_title(f'Diffusion: ᾱ={alpha_bar:.2f} (0=noise, 1=original)', fontsize=14, fontweight='bold')
    ax_img.axis('off')
    
    # 픽셀 분포 히스토그램 표시
    ax_hist.clear()
    colors = ['red', 'green', 'blue']
    channel_names = ['R', 'G', 'B']
    
    # 먼저 히스토그램을 그려서 ylim을 얻기
    for i, (color, name) in enumerate(zip(colors, channel_names)):
        channel_data = noisy_image_normalized[:, :, i].flatten()
        ax_hist.hist(channel_data, bins=50, alpha=0.6, color=color, label=f'{name} channel', density=True)
    
    ax_hist.set_xlabel('Pixel Value (Normalized 0-1)', fontsize=11)
    ax_hist.set_ylabel('Density', fontsize=11)
    ax_hist.set_title('Pixel Value Distribution (RGB Channels)', fontsize=12, fontweight='bold')
    ax_hist.legend(loc='upper right', fontsize=9)
    ax_hist.grid(True, alpha=0.3)
    ax_hist.set_xlim(0, 1)
    
    # 통계 정보 표시
    ylim_max = ax_hist.get_ylim()[1]
    for i, (color, name) in enumerate(zip(colors, channel_names)):
        channel_data = noisy_image_normalized[:, :, i].flatten()
        mean_val = np.mean(channel_data)
        std_val = np.std(channel_data)
        ax_hist.axvline(mean_val, color=color, linestyle='--', linewidth=2, alpha=0.8)
        ax_hist.text(mean_val + 0.05, ylim_max * (0.9 - i*0.15), 
                    f'{name}: μ={mean_val:.3f}, σ={std_val:.3f}', 
                    color=color, fontsize=9, fontweight='bold')
    
    # 공분산 행렬 표시 업데이트
    global cov_text
    
    if identity_mode:
        x_scale = slider_x_scale.val
        identity_scale = func_scale(x_scale)
        cov_text = ax.text(0.02, 0.98, f'Covariance Matrix:\nk * I (k={identity_scale:.2f})\n{cov[0,0]:.3f}  {cov[0,1]:.3f}\n{cov[1,0]:.3f}  {cov[1,1]:.3f}\n\n'
                           f'x_mean = {x_mean:.2f}\n'
                           f'Mean X = 2*{x_mean:.2f} = {mu_x:.2f}\n'
                           f'Mean Y = 2*{x_mean:.2f} = {mu_y:.2f}\n'
                           f'x_scale = {x_scale:.2f}\n'
                           f'Scale = 500*{x_scale:.2f} = {identity_scale:.2f}',
                           transform=ax.transAxes, fontsize=9,
                           verticalalignment='top', family='monospace',
                           bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))
    else:
        cov_text = ax.text(0.02, 0.98, f'Covariance Matrix:\n{cov[0,0]:.3f}  {cov[0,1]:.3f}\n{cov[1,0]:.3f}  {cov[1,1]:.3f}\n\n'
                           f'x_mean = {x_mean:.2f}\n'
                           f'Mean X = 2*{x_mean:.2f} = {mu_x:.2f}\n'
                           f'Mean Y = 2*{x_mean:.2f} = {mu_y:.2f}',
                           transform=ax.transAxes, fontsize=9,
                           verticalalignment='top', family='monospace',
                           bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))
    
    fig.canvas.draw_idle()

# 버튼에 모드 전환 함수 연결
button_toggle.on_clicked(toggle_mode)

# 슬라이더에 업데이트 함수 연결
# x 슬라이더 연결 (모든 모드에서 사용)
slider_x_mean.on_changed(update)
slider_x_scale.on_changed(update)
slider_alpha_bar.on_changed(update)
# 공분산 관련 슬라이더 연결 (Free 모드)
slider_sigma_x.on_changed(update)
slider_sigma_y.on_changed(update)
slider_rho.on_changed(update)
slider_cov_xy.on_changed(update)

# 초기 상태: Free 모드 (x_mean 슬라이더와 공분산 슬라이더 표시)
ax_x_mean.set_visible(True)
slider_x_mean.ax.set_visible(True)
ax_x_scale.set_visible(False)
slider_x_scale.ax.set_visible(False)
ax_alpha_bar.set_visible(True)
slider_alpha_bar.ax.set_visible(True)
ax_sigma_x.set_visible(True)
slider_sigma_x.ax.set_visible(True)
ax_sigma_y.set_visible(True)
slider_sigma_y.ax.set_visible(True)
ax_rho.set_visible(True)
slider_rho.ax.set_visible(True)
ax_cov_xy.set_visible(True)
slider_cov_xy.ax.set_visible(True)

# 초기 평균 위치 표시 (함수를 통해 계산 - 이미 위에서 계산됨)
ax.plot(init_mu_x_calc, init_mu_y_calc, 'r*', markersize=15, label=f'Mean: ({init_mu_x_calc:.2f}, {init_mu_y_calc:.2f})')
ax.legend(loc='upper right')

# 초기 노이즈 이미지 생성 및 표시 (Diffusion 모델 원리 적용)
original_normalized = original_image.astype(float) / 255.0

# Diffusion 수식: x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * epsilon
alpha_bar = init_alpha_bar
np.random.seed(42)  # 재현성을 위한 시드 설정
epsilon = np.random.normal(0, 1, (image_height, image_width, 3))

# Diffusion 수식 적용
noisy_image_normalized = np.sqrt(alpha_bar) * original_normalized + np.sqrt(1 - alpha_bar) * epsilon
noisy_image_normalized = np.clip(noisy_image_normalized, 0, 1)

ax_img.imshow(noisy_image_normalized)
ax_img.set_title(f'Diffusion: ᾱ={alpha_bar:.2f} (0=noise, 1=original)', fontsize=14, fontweight='bold')
ax_img.axis('off')

# 초기 픽셀 분포 히스토그램 표시
colors = ['red', 'green', 'blue']
channel_names = ['R', 'G', 'B']

# 먼저 히스토그램을 그려서 ylim을 얻기
for i, (color, name) in enumerate(zip(colors, channel_names)):
    channel_data = noisy_image_normalized[:, :, i].flatten()
    ax_hist.hist(channel_data, bins=50, alpha=0.6, color=color, label=f'{name} channel', density=True)

ax_hist.set_xlabel('Pixel Value (Normalized 0-1)', fontsize=11)
ax_hist.set_ylabel('Density', fontsize=11)
ax_hist.set_title('Pixel Value Distribution (RGB Channels)', fontsize=12, fontweight='bold')
ax_hist.legend(loc='upper right', fontsize=9)
ax_hist.grid(True, alpha=0.3)
ax_hist.set_xlim(0, 1)

# 통계 정보 표시
ylim_max = ax_hist.get_ylim()[1]
for i, (color, name) in enumerate(zip(colors, channel_names)):
    channel_data = noisy_image_normalized[:, :, i].flatten()
    mean_val = np.mean(channel_data)
    std_val = np.std(channel_data)
    ax_hist.axvline(mean_val, color=color, linestyle='--', linewidth=2, alpha=0.8)
    ax_hist.text(mean_val + 0.05, ylim_max * (0.9 - i*0.15), 
                f'{name}: μ={mean_val:.3f}, σ={std_val:.3f}', 
                color=color, fontsize=9, fontweight='bold')

plt.show()
