#pragma once

#include <mujoco/mujoco.h>
#include <stdexcept>

namespace roboareal {

// A restricted composition of MuJoCo's public components. Only for the
// single-threaded rigid Panda worker. Refresh cameras at the next decision
// with the ordinary full forward pass, outside this hot loop.
inline void validate_rigid(const mjModel* m, const mjData* d) {
#if mjVERSION_HEADER == 3009000
  if (m->nflex || m->ntendon || m->nplugin || d->threadpool ||
      (m->opt.enableflags & (mjENBL_SLEEP | mjENBL_ENERGY | mjENBL_FWDINV)) ||
      !(m->opt.disableflags & mjDSBL_SENSOR) ||
      (m->opt.integrator != mjINT_EULER && m->opt.integrator != mjINT_IMPLICIT &&
       m->opt.integrator != mjINT_IMPLICITFAST) ||
      mjcb_control || mjcb_sensor || mjcb_passive || mjcb_contactfilter || mjcb_act_dyn ||
      mjcb_act_gain || mjcb_act_bias)
    throw std::invalid_argument("Unsupported dynamics, callbacks or diagnostics for rigid_pipeline");
#else
  throw std::invalid_argument("rigid_pipeline requires MuJoCo 3.9.0; use split_step on other versions");
#endif
}

inline void rigid_begin(const mjModel* m, mjData* d) {
#if mjVERSION_HEADER == 3009000
  mj_checkPos(m, d);
  mj_checkVel(m, d);
  d->flg_energypos = false;
  mj_kinematics(m, d);
  mj_comPos(m, d);
  // Contact geometry, friction, inertia, islands and warm starts are required.
  mj_makeM(m, d);
  mj_factorM(m, d);
  mj_collision(m, d);
  mj_makeConstraint(m, d);
  mj_island(m, d);
  mj_projectConstraint(m, d);
  mj_transmission(m, d);
  mj_fwdVelocity(m, d);
#endif
}

// The controller writes fresh torques and finger commands between these calls.
inline void rigid_end(const mjModel* m, mjData* d) {
#if mjVERSION_HEADER == 3009000
  mj_fwdActuation(m, d);
  mj_fwdAcceleration(m, d);
  mj_fwdConstraint(m, d);
  d->flg_rnepost = false;
  mj_checkAcc(m, d);
  if (m->opt.integrator == mjINT_EULER)
    mj_Euler(m, d);
  else
    mj_implicit(m, d);
#endif
}

}  // namespace roboareal
