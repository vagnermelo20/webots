import cv2
import numpy as np
import csv
import matplotlib.pyplot as plt
from controller import Supervisor
from scipy.spatial.transform import Rotation as R 
from pupil_apriltags import Detector

# ==========================================
# CONSTANTES E CONFIGURAÇÕES
# ==========================================
TAMANHO_TAG_METROS = 0.20
MAX_FRAMES = 200
Z_OFFSET = 1.375 # 0.76 do solid, 0.6 da pose, 0.015 do geometry box/2
# ==========================================
# FUNÇÕES MODULARIZADAS
# ==========================================


def obter_imagem_cv2(camera):
    """Extrai a imagem do Webots e prepara matrizes e parâmetros para o OpenCV/Pupil."""
    width, height, fov = camera.getWidth(), camera.getHeight(), camera.getFov()
    raw_image = camera.getImage()
    
    if not raw_image:
        return None, None, None, None, None

    image_np = np.frombuffer(raw_image, dtype=np.uint8).reshape((height, width, 4))
    frame = cv2.cvtColor(image_np, cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    focal_length = width / (2 * np.tan(fov / 2))
    camera_matrix = np.array([
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1]
    ], dtype=np.float32)
    dist_coeffs = np.zeros((4, 1))
    
    camera_params = [focal_length, focal_length, width / 2, height / 2]
    
    return frame, gray, camera_matrix, dist_coeffs, camera_params

def desenhar_marcadores(frame, tag, camera_matrix, dist_coeffs):
    """Desenha a bounding box e os eixos 3D da tag detectada no frame."""
    (ptA, ptB, ptC, ptD) = tag.corners
    ptA, ptB = (int(ptA[0]), int(ptA[1])), (int(ptB[0]), int(ptB[1]))
    ptC, ptD = (int(ptC[0]), int(ptC[1])), (int(ptD[0]), int(ptD[1]))
    
    cv2.line(frame, ptA, ptB, (0, 255, 0), 2)
    cv2.line(frame, ptB, ptC, (0, 255, 0), 2)
    cv2.line(frame, ptC, ptD, (0, 255, 0), 2)
    cv2.line(frame, ptD, ptA, (0, 255, 0), 2)
    
    rvec, _ = cv2.Rodrigues(tag.pose_R)
    cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tag.pose_t.flatten(), 0.1)

def obter_ground_truth(robo):
    """Obtém posição e orientação reais do robô no simulador."""
    if robo is None:
        return (0.0, 0.0, 0.0), None

    pos_gt = robo.getPosition()
    rot_matrix_gt_1d = robo.getOrientation()
    r_gt = R.from_matrix(np.array(rot_matrix_gt_1d).reshape(3, 3))
    
    return pos_gt, r_gt

def calcular_erros_pose(no_camera, tvec, rot_matrix_est, pos_gt, r_gt):
    """Processa a álgebra linear e retorna as diferenças calculadas em cm e graus."""
    # Transformações de Posição
    matrix_4x4 = np.array(no_camera.getPose()).reshape(4, 4)
    R_cam_world = matrix_4x4[0:3, 0:3] 
    pos_cam_world = matrix_4x4[0:3, 3] 
    
    tvec_local_webots = np.array([tvec[2], -tvec[0], -tvec[1]])            
    pos_global_est = pos_cam_world + np.dot(R_cam_world, tvec_local_webots)
    
    # Conversão para o centro do robô
    x_robo_est = pos_global_est[0]
    y_robo_est = pos_global_est[1]
    z_robo_est = pos_global_est[2] - Z_OFFSET
    
    # Erros de Translação
    erro_x = abs(pos_gt[0] - x_robo_est) * 100 
    erro_y = abs(pos_gt[1] - y_robo_est) * 100 
    erro_z = abs(pos_gt[2] - z_robo_est) * 100 

    # Transformações de Orientação
    R_cv_to_wb = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    rot_global = np.dot(R_cam_world, np.dot(R_cv_to_wb, rot_matrix_est))
    
    offset_tag = R.from_euler('xz', [180, 180], degrees=True).as_matrix()
    rot_global_alinhada = np.dot(rot_global, offset_tag)
    r_est = R.from_matrix(rot_global_alinhada)
    
    # Erros de Rotação
    r_diff = r_gt.inv() * r_est 
    euler_erro_absoluto = r_diff.as_euler('zyx', degrees=True)
    
    erro_yaw = abs(euler_erro_absoluto[0])
    erro_pitch = abs(euler_erro_absoluto[1])
    erro_roll = abs(euler_erro_absoluto[2])
    
    return erro_x, erro_y, erro_z, erro_yaw, erro_pitch, erro_roll

def gerar_relatorios_e_graficos(hist):
    """Gera o arquivo CSV, os prints de estatísticas e plota os gráficos do Matplotlib."""
    print("\n Gerando relatórios")
    nome_csv = 'relatorio_erros_aruco.csv'

    # 1. Gerar CSV
    with open(nome_csv, mode='w', newline='') as file:
        writer = csv.writer(file, delimiter=';')
        writer.writerow(['Frame', 'Erro_X_cm', 'Erro_Y_cm', 'Erro_Z_cm', 'Erro_Roll_deg', 'Erro_Pitch_deg', 'Erro_Yaw_deg'])
        for i in range(MAX_FRAMES):
            writer.writerow([
                i+1, 
                round(hist['x'][i], 2), round(hist['y'][i], 2), round(hist['z'][i], 2), 
                round(hist['roll'][i], 2), round(hist['pitch'][i], 2), round(hist['yaw'][i], 2)
            ])

    # 2. Imprimir Estatísticas
    print("\n=======================================================")
    print("         RELATÓRIO")
    print("=======================================================")
    eixos = [("Eixo X (cm)", hist['x']), ("Eixo Y (cm)", hist['y']), ("Eixo Z (cm)", hist['z']), 
             ("Direção Roll (°)", hist['roll']), ("Direção Pitch (°)", hist['pitch']), ("Direção Yaw (°)", hist['yaw'])]

    for nome, dados in eixos:
        dados_np = np.array(dados)
        media, desvio_padrao, maximo = np.mean(dados_np), np.std(dados_np), np.max(dados_np)
        qtd_outliers = np.sum(dados_np > (media + (2 * desvio_padrao)))
        
        print(f"\n[{nome}]")
        print(f"  -> Média de Erro:    {media:.2f}")
        print(f"  -> Desvio Padrão:    {desvio_padrao:.2f}")
        print(f"  -> Pior Leitura:     {maximo:.2f}")
        print(f"  -> Qtd Outliers:     {qtd_outliers} frame(s)")
    print("\n=======================================================")

    # 3. Plotar Gráficos
    frames = np.arange(1, MAX_FRAMES + 1)
    plt.figure(figsize=(15, 10))
    plt.suptitle('Comportamento do Erro de Rastreamento', fontsize=16)

    # Subplot 2D Chão
    plt.subplot(2, 2, 1)
    plt.plot(frames, hist['x'], label='Erro X', color='blue', marker='o', markersize=4)
    plt.plot(frames, hist['y'], label='Erro Y', color='green', marker='o', markersize=4)
    plt.title('Erro de Posição 2D (Chão)'); plt.ylabel('Erro (cm)'); plt.xlabel('Frame')
    plt.grid(True, linestyle='--', alpha=0.6); plt.legend()

    # Subplot Altura
    plt.subplot(2, 2, 2)
    plt.plot(frames, hist['z'], label='Erro Z', color='red', marker='o', markersize=4)
    plt.title('Erro de Profundidade (Altura)'); plt.ylabel('Erro (cm)'); plt.xlabel('Frame')
    plt.grid(True, linestyle='--', alpha=0.6); plt.legend()

    # Subplot Rotação
    plt.subplot(2, 1, 2)
    plt.plot(frames, hist['roll'], label='Erro Roll', color='orange', marker='o', markersize=4)
    plt.plot(frames, hist['pitch'], label='Erro Pitch', color='cyan', marker='o', markersize=4)
    plt.plot(frames, hist['yaw'], label='Erro Yaw', color='purple', marker='o', markersize=4)
    plt.title('Erro de Orientação 3D (Roll, Pitch, Yaw)'); plt.ylabel('Erro (Graus)'); plt.xlabel('Frame')
    plt.grid(True, linestyle='--', alpha=0.6); plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('graficos_erros_aruco.png') 
    print("-> Gráficos salvos:  graficos_erros_aruco.png")


# ==========================================
# INICIALIZAÇÃO
# ==========================================
supervisor = Supervisor()
timestep = int(supervisor.getBasicTimeStep())

camera = supervisor.getDevice('lente_camera_nome')
camera.enable(timestep)
no_camera = supervisor.getFromDef("Lente_Camera")
robo_pioneer = supervisor.getFromDef("Pioneer_3-DX")

detector = Detector(families="tag36h11", nthreads=1, quad_decimate=1.0, quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25)

no_tag = supervisor.getFromDef("qrCode_cima") 

# Se ele encontrar a tag, imprime a posição global exata dela
if no_tag is not None:
    pos_absoluta_tag = no_tag.getPosition()
    print(f"=== CALIBRAÇÃO: Posição Absoluta da Tag: X={pos_absoluta_tag[0]:.4f}, Y={pos_absoluta_tag[1]:.4f}, Z={pos_absoluta_tag[2]:.4f} ===")

print("--- Sistema de Rastreamento (tag36h11) Iniciado ---")
cv2.namedWindow("Processamento OpenCV - Camera 1", cv2.WINDOW_NORMAL)

frame_count = 0
analise_concluida = False  
hist = {'x': [], 'y': [], 'z': [], 'roll': [], 'pitch': [], 'yaw': []}

# ==========================================
# LOOP PRINCIPAL
# ==========================================
while supervisor.step(timestep) != -1:
    
    if analise_concluida: continue
        
    frame, gray, camera_matrix, dist_coeffs, camera_params = obter_imagem_cv2(camera)
    if frame is None: continue

    resultados = detector.detect(gray, estimate_tag_pose=True, camera_params=camera_params, tag_size=TAMANHO_TAG_METROS)
        
    if resultados:
        tag = resultados[0] 
        desenhar_marcadores(frame, tag, camera_matrix, dist_coeffs)
        
        pos_gt, r_gt = obter_ground_truth(robo_pioneer)
        
        if pos_gt is not None:
            erros = calcular_erros_pose(no_camera, tag.pose_t.flatten(), tag.pose_R, pos_gt, r_gt)
            
            hist['x'].append(erros[0]); hist['y'].append(erros[1]); hist['z'].append(erros[2])
            hist['yaw'].append(erros[3]); hist['pitch'].append(erros[4]); hist['roll'].append(erros[5])
            
            frame_count += 1
            print(f"Coletando amostra {frame_count}/{MAX_FRAMES}...")
            
            if frame_count == MAX_FRAMES:
                gerar_relatorios_e_graficos(hist)
                supervisor.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
                analise_concluida = True 

    cv2.imshow("Processamento OpenCV - Camera 1", frame)
    cv2.waitKey(1)