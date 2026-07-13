#include <webots/robot.h>
#include <webots/supervisor.h>
#include <webots/keyboard.h>

#define PASSO 0.05 

// Restrições de espaço (Paredes, Chão e Teto)
#define X_MIN -2.14
#define X_MAX  2.14
#define Y_MIN  0.30
#define Y_MAX  2.14
#define Z_MIN  0.1
#define Z_MAX  1

int main() {
  wb_robot_init();
  int time_step = wb_robot_get_basic_time_step();
  wb_keyboard_enable(time_step);

  WbNodeRef robot = wb_supervisor_node_get_self();
  WbFieldRef translation = wb_supervisor_node_get_field(robot, "translation");

  while (wb_robot_step(time_step) != -1) {
    int key = wb_keyboard_get_key();

    // 1. Pega a posição atual
    const double *pos = wb_supervisor_field_get_sf_vec3f(translation);
    double nova_pos[3] = {pos[0], pos[1], pos[2]};

    // 2. Movimentação por Input
    if (key > 0) {
      switch (key) {
        case WB_KEYBOARD_UP:    nova_pos[1] += PASSO; break; // Frente
        case WB_KEYBOARD_DOWN:  nova_pos[1] -= PASSO; break; // Trás
        case WB_KEYBOARD_LEFT:  nova_pos[0] -= PASSO; break; // Esquerda
        case WB_KEYBOARD_RIGHT: nova_pos[0] += PASSO; break; // Direita
        case 'W': case 'w':     nova_pos[2] += PASSO; break; // Subir
        case 'S': case 's':     nova_pos[2] -= PASSO; break; // Descer
      }

      // 3. Aplicação das Restrições (Travas)
      if (nova_pos[0] < X_MIN) nova_pos[0] = X_MIN;
      if (nova_pos[0] > X_MAX) nova_pos[0] = X_MAX;
      if (nova_pos[1] < Y_MIN) nova_pos[1] = Y_MIN;
      if (nova_pos[1] > Y_MAX) nova_pos[1] = Y_MAX;
      if (nova_pos[2] < Z_MIN) nova_pos[2] = Z_MIN;
      if (nova_pos[2] > Z_MAX) nova_pos[2] = Z_MAX;

      // 4. Atualiza a posição
      wb_supervisor_field_set_sf_vec3f(translation, nova_pos);
    }

    // 5. Destrói a física completamente (Zera gravidade e inércia)
    wb_supervisor_node_reset_physics(robot);
  }

  wb_robot_cleanup();
  return 0;
}