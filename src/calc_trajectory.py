import numpy as np
import sympy
from scipy.integrate import odeint
import random
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
# import seaborn as sns
import time


class CalcTrajectory:
    """
    energy, n_trj
    calculate trajectory
    method:
    self.calc_n_trj_rk()
    """
    def __init__(
        self,
        hamiltonian_sympy, # in sympy expression
        variables, # list of sympy symbols
        kinetic_energy,
        n_step=100, 
        stepsize=20,
        ):
        # Hamiltonian
        self.hamiltonian_sympy = hamiltonian_sympy
        # variables
        self.variables = variables
        # number of DoF
        self.dof = int(len(variables) / 2)
        # number of the dimensions
        self.dim = self.dof * 2
        # total energy
        self.E = kinetic_energy + 1/2  # at (q1, q2)=(0, 1), V=1/2
        # # total number of steps / maximum number of steps
        self.n_step = n_step
        # # step size: refer to see the note in function `calc_1_trj`
        self.h = stepsize
        self._create_ode()
        # for potential energy function
        self._create_potential_lambdify()
        # for plot
        self.init_index = None

     #### Hamiltonian and ode with sympy --------------------------------
    def _create_ode(self):
        # create equation of motion
        self.hamiltons_eom = self._hamiltons_eom_symexpr(self.hamiltonian_sympy, self.variables)
        # use sympy.lambdify to accelerate the calculation
        self._ode_lambdify = sympy.lambdify(self.variables, self.hamiltons_eom, "numpy")
        self._hamiltonian_lambdify = sympy.lambdify(self.variables, self.hamiltonian_sympy, "numpy")

    def _create_potential_lambdify(self):
        p_list = self.variables[self.dof:]
        p_dict = dict.fromkeys(p_list, 0)
        # potential energy function
        V = self.hamiltonian_sympy.subs(p_dict)
        self._potential_lambdify = sympy.lambdify(
            self.variables, V, "numpy")

    # ode function to calc with scipy.ode() >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        # assign values to sympy-expressed ode
    def _func_ode_ndof(self, qp_args, t):
        # to subs sympy-equation
        dzdt = self._ode_lambdify(*qp_args)
        return dzdt
    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< ode function to calc with scipy.ode()

    # create sympy-expressed hamilton's EoM
    def _hamiltons_eom_symexpr(self, hamiltonian_sym, qp_list):
        hamiltons_eom = []
        #dq/dt = delH/delp
        for i in range(self.dof):
            hamiltons_eom.append(sympy.diff(hamiltonian_sym, qp_list[i+self.dof]))
        #dp/dt = - delH/delq
        for i in range(self.dof):
            hamiltons_eom.append(-sympy.diff(hamiltonian_sym, qp_list[i]))
        return hamiltons_eom
    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< functions used in self._create_hamiltonian_and_ode(self)
    #### <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<    

    #### for initial condition sampling >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    def initial_condition_sampling(self, seeds=None, interval=300, n_sample=1000, check_sampling=False, fig_path=None):
        """
        seeds: list of tentative initial seeds
            if None, [0, 1, 2, ..., 9]
            the length of this list * 100 be the number of total initial conditions
        """
        if seeds is None:
            seeds = list(range(10))
        # initial conditions
        initial_conditions = np.empty((0, self.dim))
        for seed in seeds:
            init = self._microcanonical_sampling(seed, interval=interval, n_sample=n_sample, check_sampling=check_sampling)
            initial_conditions = np.vstack((initial_conditions, init))
        # if check_sampling:
        #     # sns.set_theme()
        #     fig, ax = plt.subplots()
        #     ax.scatter(initial_conditions[:, 1], initial_conditions[:, 2], s=2) # sampled points on (q2, q3)
        #     ax.set_title("sampled initial conditions on $q_2$-$q_3$ plane")
        #     ax.set_xlabel("$q_2$")
        #     ax.set_ylabel("$q_3$")
        #     ax.set_aspect('equal')
        #     if fig_path is not None:
        #         plt.savefig(fig_path)
        #     else:
        #         plt.show()
        # print(f"Total {int(len(seeds)*n_sample)} microcanonical initial condition sampling is done.")
        return initial_conditions

    # microcanonical sampling
    def _microcanonical_sampling(self, seed, interval=300, n_sample=1000, check_sampling=False):
        r"""
        Note:
        --------
        This microcanonical sammpling consists of the following 4 steps:
        1. Randomly sample tentative initial condition on the surface 
            \Sigma = (q, p | H = E, q_1=0, p_1=0)
            (self._random_seed_sampling())
        2. Calculate the trajectory with self.calc_1_trj() 
            under the constraint "q_1=0, p_1=0" in 3000 steps.
        3. Calculate trajectory under the constraint.
            Sample the position $q$ every 300 steps. 
        4. Calculate the kinetic energy $K = E - V(q)$, 
            and equally distribute the kinetic energy to $p_i$.
        Then we obtain 1000 initial conditions.
        """
        start = time.time()
        # 1. randomely sample initial condition
        random_init = self._random_seed_sampling(seed)

        # 2. calculate the trajectory
        ## create new eom with constraint q2=0, p2=0
        variables = self.variables
        eom_constraint = [self.hamiltons_eom[i].subs({variables[1]:0, variables[self.dof+1]:0})
                          for i in range(len(self.hamiltons_eom))]
        self._ode_lambdify_constraint = sympy.lambdify(variables, eom_constraint, "numpy")
        # calculate trajectory 3000 + 300 * 100 steps
        n_step = 3000 + interval * n_sample
        t_step = [self.h * i for i in range(n_step+1)]
        trj_constraint = odeint(self._func_ode_ndof_constraint, random_init, t_step)

        # 3. sample the position q every 300 steps after 3000 steps
        sampled_inits = trj_constraint[3300::300]
        q_arr = sampled_inits[:, :self.dof]

        # 4. sample the momenta p
        ## first calculate the potential energy
        sampled_potentials = self._calc_potential_value(sampled_inits)
        ## then calculate the total kinetic energy
        kinetic_energies = self.E - sampled_potentials
        ## then equally distribute the kinetic energy to p_i
        ## p_i = sqrt(2 * K_i / n)
        ### eq_ps = [p^1, p^2, ..., p^k, ..., p^n] where k is the index of trajectory
        eq_ps = np.sqrt( 2 * kinetic_energies / self.dof)
        ### eq_ps_arr = [[p^1, p^1, ..., p^1], [p^2, p^2, ..., p^2], ...]
        eq_ps_arr = np.tile(eq_ps, (self.dof, 1)).T
        rng = np.random.default_rng(seed+1000) # we should assign large seed number
        rand_matrix = rng.choice([-1, 1], size=eq_ps_arr.shape)
        p_arr = eq_ps_arr * rand_matrix
        ## then combine q and p
        qp_arr = np.concatenate([q_arr, p_arr], axis=1)
        print(f"{n_sample} microcanonical initial condition sampling is done. seed={seed}, computation time={time.time()-start:.2f} sec")

        return qp_arr

    def _random_seed_sampling(self, seed):
        """
        nuber: number of initial conditions to sample
        return: [array([]), array([]), ...]
        ------
        Note:
        This method is almost same as self.tentative_init_sampling() method.
        The defference is that this method does not sample p1 not only q1,
        However, for the uploading the code in the future, I will leave this method as it is.
        (self.tentative_init_sampling() may be deleted in the future.)
        ------
        In this simulation, suppose that Hénon-Heiles system and q2=1, p2=0 (on the upper saddle point)
        specific condition.
        """
        while True:
            ## sample on (q1, p1) space
            ## p1**2/2 + 3*q1**2/2 + 1/6 = E

            ## get random sample in hyperball
            radius = np.sqrt(2 * (self.E - 1/6))
            ### random_vars = [p1, sqrt(3)*q1]
            random_vars = self._f_n_ball(n_parameter=2, radius=radius, seed=seed)

            # prepare q p list
            p1 = random_vars[0]
            q1 = random_vars[1] / np.sqrt(3)
            qp_list = np.array([q1, 0, p1, 0])  # [q1, q2, p1, p2]

            # substitute the values into the Hamiltonian
            hamiltonian_value = self.hamiltonian_sympy.subs(list(zip(self.variables, qp_list)))
            # calculate difference betweeen true energy value and the sampled value
            diff = self.E - hamiltonian_value
            # calculate kinetic energy
            kinetic_energy = np.sum(qp_list[self.dof:]**2) / 2
            # Redo if excess energy is larger than the kinetic energy
            if diff < 0:
                if kinetic_energy + diff < 0:
                    print(f"Excess energy is larger than the kinetic energy! \
                        random seed is updated! {seed} -> {seed+10000000} ")
                    seed += 10000000
                    continue
            # modify the momenta
            modify_coeff = np.sqrt(float(kinetic_energy / (kinetic_energy + diff)))
            p_list = qp_list[self.dof:] / modify_coeff
            qp_list = np.concatenate([qp_list[:self.dof], p_list])
            # print(self.H_cp.subs(list(zip(self.H_cp.coord.vars, qp_list))))
            break
        return qp_list

    # random sampling on the unit hyper-sphere
    def _f_n_sphere(self, dim, seed):
        if seed is not None:
            random.seed(seed)
        while True:
            x = np.array([random.normalvariate(0, 1) for rdm in range(dim)])
            r = np.linalg.norm(x)
            if r != 0.:
                return x/r

    # initial condition sampling from inside the n-ball (r=radius)
    def _f_n_ball(self, n_parameter, radius, seed):
        """
        Uniform distribution in the n-ball with given radius
        ---
        n_parameter: number of initial conditions to sample
        return: [array([]), array([]), ...]
        """
        # uniform distribution on the hyper-sphere
        sphere = np.array(self._f_n_sphere(n_parameter, seed))
        # normalize the uniform distribution in the radial direction
        uniform_rad_norm = np.power(random.random(), 1/n_parameter) * radius
        ball = uniform_rad_norm * sphere
        return ball


    def _func_ode_ndof_constraint(self, qp_args, t):
        # to subs sympy-equation
        dzdt = self._ode_lambdify_constraint(*qp_args)
        return dzdt

    def _check_sampling(self, trj, sample, seed, fig_path=None):
        ## check that trajectory does not diverging
        potential_trj = self._calc_potential_value(trj)
        xaxis = list(range(len(trj)))
        # sns.set_theme()
        fig, axs = plt.subplots(1, 3, squeeze=False, figsize=(12, 4))
        axs[0][0].plot(xaxis[:200], potential_trj[:200])
        axs[0][0].set_title("Potential (200 steps extracted)")
        axs[0][1].set_aspect('equal')
        # axs[0][1].plot(trj[:200, 1]*np.sqrt(omega_2), trj[:200, 2]*np.sqrt(omega_3)) # (q2, q3)
        axs[0][1].scatter(trj[:200, 1], trj[:200, 2], s=2) # trajectory on (q2, q3)
        axs[0][1].set_title("trajectory on $q_2$-$q_3$ plane (200 steps)")
        axs[0][2].set_aspect('equal')
        # axs[0][2].scatter(sample[:, 1]*np.sqrt(omega_2), sample[:, 2]*np.sqrt(omega_3), s=2) # sampled points on (q2, q3)
        axs[0][2].scatter(sample[:, 1], sample[:, 2], s=2) # sampled points on (q2, q3)
        axs[0][2].set_title("sampled initial conditions on $q_2$-$q_3$ plane")
        plt.suptitle(f"check sampling: $E ={self.E}$, seed={seed}")
        if fig_path is not None:
            plt.savefig(fig_path)
        else:
            plt.show()
    #### <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< for initial condition sampling


    # Methods to calculate trajectory >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    #  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    def calc_1_trj_nstep(self, initial_condition):
        """
        calc 1 trajectory with n step.
        No stopping condition.
        Input:
            initial_condition: list, (ndarray)
                initial condition for the trajectory
        Output;
            qp_trj: ndarray
                trajectory of the system
        """
        #### Note: Currently, the unit of this system is atomic mass unit (amu).
        #### Original time development is in femtosecond (fs), and 0.5 fs is used as the time step.
        #### 1 a.u.(time) = 2.4188843265857(47)*10**−2 fs.
        #### Therefore, 0.5 fs \approx 20 a.u.(time).
        #### Thus, the time step is set to 20 a.u.(time). -> self.h = 20
        t_step_forward = [self.h * i for i in range(self.n_step+1)]
        t_step_backward = t_step_forward[::-1]
        # time integral (forward and inverse)
        qp_trj_forward = odeint(self._func_ode_ndof, initial_condition, t_step_forward)
        qp_trj_backward = odeint(self._func_ode_ndof, initial_condition, t_step_backward)
        # # remove the duplicate initial points
        qp_trj_forward = qp_trj_forward[1:]
        # summarize the two trajectories
        qp_trj = np.vstack((qp_trj_backward[::-1], qp_trj_forward))
        # qp_trj = qp_trj_forward
        return qp_trj

    def _calc_hamiltonian_value(self, trajectory):
        hamiltonian_trj = np.apply_along_axis(
            lambda row: self._hamiltonian_lambdify(*row), 
            axis=1, arr=trajectory)
        return hamiltonian_trj
    
    def _calc_potential_value(self, trajectory):
        potential_trj = np.apply_along_axis(
            lambda row: self._potential_lambdify(*row), 
            axis=1, arr=trajectory)
        return potential_trj
