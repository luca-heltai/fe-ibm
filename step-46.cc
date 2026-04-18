// @sect3{Include files}

// We start by including all the necessary
// deal.II header files and some C++ related
// ones. Each one of them has been discussed
// in previous tutorial programs, so we will
// not get into details here.
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/thread_management.h>
#include <deal.II/base/utilities.h>
#include <deal.II/base/work_stream.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q_eulerian.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_ilu.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/fe_field_function.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <deal.II/sundials/ida.h>

#include <Sacado.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <type_traits>
#include <typeinfo>

// Finally we import all the deal.II
// names to the global namespace
using namespace dealii;
using namespace dealii::Functions;

template <int dim, int immersed_dim = dim>
class ProblemParameters : public ParameterHandler
{
public:
  ProblemParameters(const std::string &parameter_file = "immersed_fem.prm");
  // Degree of approximation for
  // the finite element space of
  // the velocity and
  // displacements. This has to be
  // greater than one
  unsigned int degree;
  // Fluid density
  double rho_f;
  // Fluid viscosity
  double eta_f;
  // Solid density
  double rho_s;
  // Solid viscosity
  double eta_s;

  // Elastic moduli of the
  // immersed solid
  SymmetricTensor<4, immersed_dim> C_s;

  // Time step

  double dt;
  // Final time
  double T;

  // Initial deformation of the
  // solid
  ParsedFunction<immersed_dim> W_0;
  // Initial velocity of the system
  ParsedFunction<dim> u_0;
  // Dirichlet Boundary conditions
  ParsedFunction<dim> u_g;
  // Dirichlet Boundary conditions
  ParsedFunction<dim> u_gt;

  // Forcing term
  ParsedFunction<dim> force;

  // Mesh refinements
  unsigned int ref_f;
  unsigned int ref_s;

  std::map<types::boundary_id, const Function<dim> *> boundary_map;
  std::map<types::boundary_id, const Function<dim> *> boundary_map_t;
  std::map<types::boundary_id, const Function<dim> *> zero_boundary_map;

  std::vector<bool> component_mask;

  std::map<unsigned int, double> boundary_values;
  std::map<unsigned int, double> boundary_values_t;

  bool update_jacobian_continuously;

  bool same_density;

  bool same_viscosity;

  bool solid_is_compressible;

  bool semi_implicit;

  bool use_sundials;

  bool fix_pressure;

  double pressure_constant;

  std::string solid_mesh;

  std::string fluid_mesh;

  std::string output_name;

  SUNDIALS::IDA<Vector<double>>::AdditionalData dae_data;
};

template <int dim, int immersed_dim>
ProblemParameters<dim, immersed_dim>::ProblemParameters(
  const std::string &parameter_file)
  : W_0(dim)
  , u_0(dim + 1)
  , u_g(dim + 1)
  , u_gt(dim + 1)
  , force(dim + 1)
  , component_mask(dim + 1, true)
  , dae_data()
{
  this->enter_subsection("W0");
  ParsedFunction<immersed_dim>::declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("u0");
  ParsedFunction<dim>::declare_parameters(*this, dim + 1);
  this->leave_subsection();

  this->enter_subsection("ug");
  ParsedFunction<dim>::declare_parameters(*this, dim + 1);
  this->leave_subsection();

  this->enter_subsection("ugt");
  ParsedFunction<dim>::declare_parameters(*this, dim + 1);
  this->leave_subsection();

  this->enter_subsection("force");
  ParsedFunction<dim>::declare_parameters(*this, dim + 1);
  this->leave_subsection();

  this->enter_subsection("DAE");
  this->declare_entry("Initial time",
                      std::to_string(dae_data.initial_time),
                      Patterns::Double());
  this->declare_entry("Final time",
                      std::to_string(dae_data.final_time),
                      Patterns::Double());
  this->declare_entry("Initial step size",
                      std::to_string(dae_data.initial_step_size),
                      Patterns::Double());
  this->declare_entry("Min step size",
                      std::to_string(dae_data.minimum_step_size),
                      Patterns::Double());
  this->declare_entry("Output period",
                      std::to_string(dae_data.output_period),
                      Patterns::Double());
  this->declare_entry("Absolute error tolerance",
                      std::to_string(dae_data.absolute_tolerance),
                      Patterns::Double());
  this->declare_entry("Relative error tolerance",
                      std::to_string(dae_data.relative_tolerance),
                      Patterns::Double());
  this->declare_entry("Maximum number of nonlinear iterations",
                      std::to_string(dae_data.maximum_non_linear_iterations),
                      Patterns::Integer(1));
  this->declare_entry("Maximum number of nonlinear iterations for IC",
                      std::to_string(dae_data.maximum_non_linear_iterations_ic),
                      Patterns::Integer(1));
  this->declare_entry("Maximum BDF order",
                      std::to_string(dae_data.maximum_order),
                      Patterns::Integer(1));
  this->declare_entry("Ignore algebraic terms for error computations",
                      dae_data.ignore_algebraic_terms_for_errors ? "true" :
                                                                   "false",
                      Patterns::Bool());
  this->declare_entry("Provide jacobian preconditioner",
                      "true",
                      Patterns::Bool());
  this->declare_entry("Provide jacobian product", "true", Patterns::Bool());
  this->declare_entry("Use iterative algorithm", "true", Patterns::Bool());
  this->leave_subsection();

  this->declare_entry("Fluid refinement", "4", Patterns::Integer());
  this->declare_entry("Solid refinement", "1", Patterns::Integer());
  this->declare_entry("Delta t", ".1", Patterns::Double());
  this->declare_entry("Final t", "1", Patterns::Double());
  this->declare_entry("Update J cont", "false", Patterns::Bool());
  this->declare_entry("Fluid density", "1", Patterns::Double());
  this->declare_entry("Fluid viscosity", "1", Patterns::Double());
  this->declare_entry("Solid viscosity", "1", Patterns::Double());
  this->declare_entry("Solid density", "1", Patterns::Double());
  this->declare_entry("Solid is compressible", "false", Patterns::Bool());
  this->declare_entry("Semi-implicit scheme", "true", Patterns::Bool());
  this->declare_entry("Use sundials", "false", Patterns::Bool());
  this->declare_entry("Fix one dof of p", "false", Patterns::Bool());
  this->declare_entry("Solid pressure constant", "0.", Patterns::Double());
  this->declare_entry("Solid mesh",
                      "../mesh/solid_square.inp",
                      Patterns::Anything());
  this->declare_entry("Fluid mesh",
                      "../mesh/fluid_square.inp",
                      Patterns::Anything());
  this->declare_entry("Output base name", "out/square", Patterns::Anything());
  this->declare_entry("Dirichlet BC indicator", "1", Patterns::Integer(0, 254));

  if (std::ifstream(parameter_file.c_str()))
    this->parse_input(parameter_file, "", true);
  else
    {
      std::ofstream ofile(parameter_file.c_str());
      this->print_parameters(ofile,
                             ParameterHandler::Short | ParameterHandler::PRM);
      AssertThrow(false,
                  ExcMessage("Generated " + parameter_file + " for you"));
    }
  {
    std::ofstream ofile("used_parameters.prm");
    this->print_parameters(ofile,
                           ParameterHandler::Short | ParameterHandler::PRM);
  }

  this->enter_subsection("W0");
  W_0.parse_parameters(*this);
  this->leave_subsection();

  this->enter_subsection("u0");
  u_0.parse_parameters(*this);
  this->leave_subsection();

  this->enter_subsection("ug");
  u_g.parse_parameters(*this);
  this->leave_subsection();

  this->enter_subsection("ugt");
  u_gt.parse_parameters(*this);
  this->leave_subsection();

  this->enter_subsection("force");
  force.parse_parameters(*this);
  this->leave_subsection();

  this->enter_subsection("DAE");
  dae_data.initial_time       = this->get_double("Initial time");
  dae_data.final_time         = this->get_double("Final time");
  dae_data.initial_step_size  = this->get_double("Initial step size");
  dae_data.minimum_step_size  = this->get_double("Min step size");
  dae_data.output_period      = this->get_double("Output period");
  dae_data.absolute_tolerance = this->get_double("Absolute error tolerance");
  dae_data.relative_tolerance = this->get_double("Relative error tolerance");
  dae_data.maximum_non_linear_iterations =
    this->get_integer("Maximum number of nonlinear iterations");
  dae_data.maximum_non_linear_iterations_ic =
    this->get_integer("Maximum number of nonlinear iterations for IC");
  dae_data.maximum_order = this->get_integer("Maximum BDF order");
  dae_data.ignore_algebraic_terms_for_errors =
    this->get_bool("Ignore algebraic terms for error computations");
  this->leave_subsection();

  ref_f                        = this->get_integer("Fluid refinement");
  ref_s                        = this->get_integer("Solid refinement");
  dt                           = this->get_double("Delta t");
  T                            = this->get_double("Final t");
  update_jacobian_continuously = this->get_bool("Update J cont");

  rho_f = this->get_double("Fluid density");
  eta_f = this->get_double("Fluid viscosity");

  rho_s = this->get_double("Solid density");
  eta_s = this->get_double("Solid viscosity");

  same_viscosity        = (eta_s == eta_f);
  same_density          = (rho_s == rho_f);
  semi_implicit         = this->get_bool("Semi-implicit scheme");
  solid_is_compressible = this->get_bool("Solid is compressible");
  use_sundials          = this->get_bool("Use sundials");
  fix_pressure          = this->get_bool("Fix one dof of p");
  pressure_constant     = this->get_double("Solid pressure constant");

  solid_mesh  = this->get("Solid mesh");
  fluid_mesh  = this->get("Fluid mesh");
  output_name = this->get("Output base name");

  unsigned char id = this->get_integer("Dirichlet BC indicator");

  component_mask[dim] = false;
  static Functions::ZeroFunction<dim> zero(dim + 1);
  zero_boundary_map[id] = &zero;
  boundary_map[id]      = &u_g;
  boundary_map_t[id]    = &u_gt;

  degree = 2;
}

// The following class defines objects consisting
// a "fluid" domain that contains a "solid" domain.
// The fluid domain is a dim-dimensional manifold.
// Hence, when using the FEM, the triangulation for the
// fluid domain is of dimension "dim".  The immersed solid
// can be a manifold of dimension lower than that of the fluid.
// Therefore, an "immersed_dim" dimension parameter is used to
// allow a user to specify the dimension of the immersed
// domain.  The default value of immersed_dim is dim.

template <int dim, int immersed_dim = dim>
class ImmersedFEM
{
public:
  // No default constructor is defined.  When defining
  // an object of class ImmersedFEM, the object in question
  // must be initialized via the parameters specified
  // in the private member "par", which is an object of
  // class "ProblemParameters" also templated on the parameters
  // dim and immersed_dim.
  ImmersedFEM(ProblemParameters<dim, immersed_dim> &par);
  ~ImmersedFEM();

  using SacDouble = Sacado::Fad::DFad<double>;

  void
  run();

private:
  // The object containing the problem parameters.
  ProblemParameters<dim, immersed_dim> &par;

  // The map with boundary values and the vector
  // containing the boundary indicators.
  // These two objects pertain to the fluid domain only.
  std::map<unsigned int, double>  boundary_values;
  std::vector<types::boundary_id> boundary_indicators;

  // The triangulations for the fluid and the solid.
  // Since the solid can be a manifold of dimension
  // lower than that of the fluid, the triangulation for
  // the solid domain is templated accordingly.
  Triangulation<dim>               tria_f;
  Triangulation<immersed_dim, dim> tria_s;

  // The FESystems for the fluid and the solid.
  // Since the solid can be a manifold of dimension
  // lower than that of the fluid, the triangulation for
  // the solid domain is templated accordingly.
  // The degrees of freedom of the fluid domain pertain to
  // two fields, namely, the velocity, which is a vector field
  // with dim components, and the pressure, which is a scalar
  // field.  The degrees of freedom of the solid domain typically
  // pertain only to the displacement field, which is a field with
  // dim components with support over the immersed manifold of
  // immersed_dim dimension.
  FESystem<dim>               fe_f;
  FESystem<immersed_dim, dim> fe_s;

  // The dof_handlers for the FESystems defined above
  // and templated accordingly.
  DoFHandler<dim>               dh_f;
  DoFHandler<immersed_dim, dim> dh_s;

  // The triangulation defined for the immersed domain defines the
  // reference configuration of the immersed domain, where
  // reference (and later current) configuration must be understood
  // in the sense of continuum mechanics.  As the immersed domain
  // moves through the fluid, it is important to be able to
  // conveniently describe quantities defined over the immersed
  // domain according to an Eulerian view.  It is therefore
  // convenient to define a MappingQEulerian object that will
  // support such a description.  To be sure, the statement below
  // only defines a point to the mapping object in question.
  MappingQEulerian<immersed_dim, Vector<double>, dim> *mapping;

  // The quadrature objects for the fluid and solid domains.
  QGauss<dim>          quad_f;
  QGauss<immersed_dim> quad_s;

  // Constraints and sparsity pattern
  AffineConstraints<double> constraints_f;
  AffineConstraints<double> constraints_s;
  BlockSparsityPattern      sparsity;

  // We write the system as
  //    F(xi_n, xi_n_1, t ) = 0,
  // where xi is a list of three fields, two of which are vector
  // fields.  Specifically, we have xi = (u, p, W).
  // xi_n and x_n_1 are the values of xi at the iterations
  // n and n + 1, respectively.
  // To solve this problem, we will therefore need to compute the
  // Jacobian of the function F.  Accordingly an object of type
  // BlockSparseMatrix is defined to
  BlockSparseMatrix<double> JF;


  // This vector contains all the
  // informations of the system at
  // current time. Velocity,
  // pressure and solid
  // displacement.
  BlockVector<double> current_xi;

  // This vector contains all the
  // informations of the system at
  // previous time. Velocity,
  // pressure and solid
  // displacement.
  BlockVector<double> previous_xi;

  // Approximation of the
  // "normalized" velocity [TBD]
  BlockVector<double> xit;

  // Approximation of the current xi
  BlockVector<double> xi;

  BlockVector<double> newton_update;

  Vector<double> pressure_average;
  Vector<double> unit_pressure;
  // Same as above, at time n-1.

  BlockVector<double> current_res;

  // Number of degrees of freedom
  // for each component of the
  // system
  unsigned int n_dofs_u, n_dofs_p, n_dofs_up, n_dofs_W, n_total_dofs;

  // This is the matrix that will be inverted when
  // solving the problem.
  SparseDirectUMFPACK JF_inv;

  // The following functions define the inner workings of the
  // class.

  // As typical, we need to define the appropriate
  // triangulations and distribute the degree of freedom over
  // them.  In this particular implementation, it is
  // understood that two grids need to be provided, one for
  // the container domain and the other for the immersed
  // domain.  In both cases, the UCD format is used and the
  // naming convention is as follows:
  // "fluid_[dim]d.inp" for the container domain, and
  // "solid_[immersed_dim]d.inp" for the immersed domain.
  // In either case, [dim] and [immersed_dim] must match the
  // the values of the parameters dim and immersed_dim,
  // respectively.
  void
  create_triangulation_and_dofs();

  template <class Type>
  void
  apply_constraints(std::vector<Type>               &local_res,
                    const std::vector<Type>         &local_x,
                    const std::vector<unsigned int> &dofs);


  void
  apply_current_bc(BlockVector<double> &vec, const double time);

  void
  compute_current_bc(const double time);

  template <class Type>
  inline bool
  is_sacado(const Type &t) const
  {
    return (typeid(SacDouble) == typeid(t));
  }



  void
  initialize();
  // Build the sparsity of the
  // system.
  void
  assemble_sparsity(Mapping<immersed_dim, dim> &mapping);

  void
  assemble_zero_mean_value_constraints();

  // Compute the Jacobian of the
  // residual for time derivative
  // xit and state xi. The final
  // system is viewed as
  // F(xit,xi,t)=0. The Jacobian
  // that is assembled is
  // alpha*dF/dxit+dF/dxi
  void
  assemble_Jacobian(BlockVector<double>       &residual,
                    BlockSparseMatrix<double> &Jacobian,
                    const BlockVector<double> &xit,
                    const BlockVector<double> &xi,
                    const double               alpha,
                    const double               t);

  // Compute the residual and the
  // Jacobian of the residual for time
  // derivative xit and state
  // xi. The final system is viewed
  // as F(xit,xi,t)=0. The Jacobian
  // that is assembled is
  // dF/dxit+alpha*dF/dxi
  template <class Type>
  void
  assemble_residual_template(BlockVector<double>       &residual,
                             BlockSparseMatrix<double> &Jacobian,
                             const BlockVector<double> &xit,
                             const BlockVector<double> &xi,
                             const double               alpha,
                             const double               t);

  template <class Type>
  inline void
  set_to_zero(Type &v) const;

  template <class Type>
  inline void
  set_to_zero(Table<2, Type> &v) const;

  template <class Type>
  inline void
  set_to_zero(std::vector<Type> &v) const;

  template <class Type>
  inline void
  localize(std::vector<Type>               &local_x,
           const Vector<double>            &global_xt,
           const Vector<double>            &global_x,
           const unsigned int               inner_offset,
           const unsigned int               outer_offset,
           const std::vector<unsigned int> &dofs);

  template <class Type>
  inline void
  localize_fields(std::vector<std::vector<Type>> &local_ut,
                  std::vector<std::vector<Type>> &local_u,
                  std::vector<Table<2, Type>>    &local_grad_u,
                  std::vector<Type>              &local_p,
                  const FEValues<dim>            &fe_v,
                  const std::vector<Type>        &local_x) const;
  template <class Type>
  inline void
  localize_fields(std::vector<std::vector<Type>>    &local_Wt,
                  std::vector<std::vector<Type>>    &local_W,
                  std::vector<Table<2, Type>>       &local_F,
                  std::vector<Table<2, Type>>       &local_F_dot,
                  std::vector<Table<2, Type>>       &local_F_inv,
                  std::vector<Type>                 &local_J,
                  const FEValues<immersed_dim, dim> &fe_v,
                  const std::vector<Type>           &local_x) const;

  template <class Type>
  inline void
  distribute(BlockVector<double>             &residual,
             BlockSparseMatrix<double>       &Jacobian,
             const std::vector<Type>         &local_res,
             const std::vector<unsigned int> &dofs_f,
             const std::vector<unsigned int> &dofs_s,
             const double                     alpha) const;

  template <class Type>
  inline void
  distribute(Vector<double>                  &residual,
             SparseMatrix<double>            &Jacobian,
             const std::vector<Type>         &local_res,
             const std::vector<unsigned int> &dofs,
             const unsigned int               inner_offset,
             const double                     alpha) const;

  inline void
  distribute_extra(BlockSparseMatrix<double>       &Jacobian,
                   const std::vector<SacDouble>    &local_res_extra,
                   const std::vector<unsigned int> &dofs_s,
                   const double                     alpha) const;

  template <class Type>
  inline Table<2, Type>
  piola(const Table<2, Type> &F) const;


  template <class Type>
  inline Table<2, Type>
  deviatoric(const Table<2, Type> &P,
             const Table<2, Type> &F,
             const Table<2, Type> &Finv) const;
  template <class Type>
  inline Type
  spherical(const Table<2, Type> &P, const Table<2, Type> &F) const;

  template <class Type>
  inline Type
  jacobian(const Table<2, Type> &F) const;

  template <class Type>
  inline Table<2, Type>
  inverse(const Table<2, Type> &F) const;


  /** Interface to OdeArgument */

  virtual unsigned int
  n_dofs() const
  {
    return n_total_dofs;
  };

  virtual void
  output_step(const double          t,
              const Vector<double> &solution,
              const unsigned int    step_number,
              const double          h);

  virtual int
  residual(const double          t,
           Vector<double>       &dst,
           const Vector<double> &src_yy,
           const Vector<double> &src_yp);

  void
  residual(const double               t,
           BlockVector<double>       &dst,
           const BlockVector<double> &src_yy,
           const BlockVector<double> &src_yp);

  virtual int
  jacobian(const double          t,
           Vector<double>       &dst,
           const Vector<double> &src_yy,
           const Vector<double> &src_yp,
           const Vector<double> &src,
           const double          alpha);

  virtual int
  setup_jacobian_prec(const double          t,
                      const Vector<double> &src_yy,
                      const Vector<double> &src_yp,
                      const double          alpha);

  virtual int
  jacobian_prec(const double          t,
                Vector<double>       &dst,
                const Vector<double> &src_yy,
                const Vector<double> &src_yp,
                const Vector<double> &src,
                const double          alpha);

  virtual Vector<double> &
  differential_components();

  double scaling;

  double previous_time;

  std::ofstream global_info_file;

  std::vector<std::pair<double, std::string>> fluid_pvd_records;
  std::vector<std::pair<double, std::string>> solid_pvd_records;
};


template <int dim, int immersed_dim>
ImmersedFEM<dim, immersed_dim>::ImmersedFEM(
  ProblemParameters<dim, immersed_dim> &par)
  : par(par)
  , fe_f(FE_Q<dim>(par.degree), dim, FE_DGP<dim>(par.degree - 1), 1)
  , fe_s(FE_Q<immersed_dim, dim>(par.degree), dim)
  , dh_f(tria_f)
  , dh_s(tria_s)
  , quad_f(par.degree + 2)
  , quad_s(par.degree + 2)
{
  if (par.degree <= 1)
    std::cout
      << " WARNING: The chosen pair of finite element spaces is not stable."
      << std::endl
      << " The obtained results will be nonsense" << std::endl;

  create_triangulation_and_dofs();

  global_info_file.open((par.output_name + "_global.gpl").c_str());
}


template <int dim, int immersed_dim>
ImmersedFEM<dim, immersed_dim>::~ImmersedFEM()
{
  delete mapping;
  global_info_file.close();
}


template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::apply_current_bc(BlockVector<double> &vec,
                                                 const double         t)
{
  compute_current_bc(t);
  std::map<unsigned int, double>::iterator it    = par.boundary_values.begin(),
                                           itend = par.boundary_values.end();

  if (vec.size() != 0)
    for (; it != itend; ++it)
      vec.block(0)(it->first) = it->second;
  else
    for (; it != itend; ++it)
      constraints_f.set_inhomogeneity(it->first, it->second);
}



template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::compute_current_bc(const double t)
{
  par.u_g.set_time(t);
  par.u_gt.set_time(t);
  VectorTools::interpolate_boundary_values(dh_f,
                                           par.boundary_map,
                                           par.boundary_values,
                                           ComponentMask(par.component_mask));
  VectorTools::interpolate_boundary_values(dh_f,
                                           par.boundary_map_t,
                                           par.boundary_values_t,
                                           ComponentMask(par.component_mask));

  std::vector<unsigned int> dofs(fe_f.dofs_per_cell);
  dh_f.begin_active()->get_dof_indices(dofs);
  unsigned int id = 0;
  // Find the first pressure dof
  if ((par.solid_is_compressible == false) && (par.fix_pressure == true))
    {
      while (true)
        {
          if (fe_f.system_to_component_index(id).first == dim)
            break;
          else
            ++id;
        }
      par.boundary_values[dofs[id]]   = 0;
      par.boundary_values_t[dofs[id]] = 0;
    }
}


// Functions dealing with the creation of the triangulation
// and distribution of the degrees of freedom.
// Two grids need to be provided, one for
// the container domain and the other for the immersed
// domain.  In both cases, the UCD format is used and the
// naming convention is as follows:
// "fluid_[dim]d.inp" for the container domain, and
// "solid_[immersed_dim]d.inp" for the immersed domain.
// In either case, [dim] and [immersed_dim] must match the
// the values of the parameters dim and immersed_dim,
// respectively.
template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::create_triangulation_and_dofs()
{
  // As specified in the documentation for the "GridIn" class
  // the triangulation corresponding to a grid needs to be
  // empty at this time.
  GridIn<dim> grid_in_f;
  grid_in_f.attach_triangulation(tria_f);

  {
    std::ifstream file(par.fluid_mesh.c_str());
    Assert(file, ExcFileNotOpen(par.fluid_mesh.c_str()));
    grid_in_f.read_ucd(file);
  }

  GridIn<immersed_dim, dim> grid_in_s;
  grid_in_s.attach_triangulation(tria_s);

  {
    std::ifstream file(par.solid_mesh.c_str());
    Assert(file, ExcFileNotOpen(par.solid_mesh.c_str()));
    grid_in_s.read_ucd(file);
  }

  std::cout << "Number of fluid refines = " << par.ref_f << std::endl;
  tria_f.refine_global(par.ref_f);
  std::cout << "Number of active cells: " << tria_f.n_active_cells()
            << std::endl;

  std::cout << "Number of solid refines = " << par.ref_s << std::endl;
  tria_s.refine_global(par.ref_s);
  std::cout << "Number of active cells: " << tria_s.n_active_cells()
            << std::endl;
  // Initialization of the boundary_indicators vector
  boundary_indicators = tria_f.get_boundary_ids();

  // Distribution of the degrees of freedom.
  // Both for the solid and fluid domains, the dofs are
  // renumbered first globally and then by component.
  dh_f.distribute_dofs(fe_f);
  DoFRenumbering::Cuthill_McKee(dh_f);

  // Now renumber also velocity and
  // pressure wise, and store the
  // number of dofs.  This is due to the fact that
  // we are storing the information pertaining to the various
  // components of the system in block matrix.
  std::vector<unsigned int> block_component(dim + 1, 0);
  block_component[dim] = 1;
  DoFRenumbering::component_wise(dh_f, block_component);

  const std::vector<types::global_dof_index> dofs_per_block =
    DoFTools::count_dofs_per_fe_block(dh_f, block_component);

  // Accounting of the number of degrees of freedom for the
  // fluid domain on a block by block basis.
  n_dofs_u  = dofs_per_block[0];
  n_dofs_p  = dofs_per_block[1];
  n_dofs_up = dh_f.n_dofs();

  // Simply distribute dofs on the
  // solid displacement.
  dh_s.distribute_dofs(fe_s);
  DoFRenumbering::Cuthill_McKee(dh_s);

  n_dofs_W     = dh_s.n_dofs();
  n_total_dofs = n_dofs_up + n_dofs_W;

  std::cout << "dim (V_h) = " << n_dofs_u << std::endl
            << "dim (Q_h) = " << n_dofs_p << std::endl
            << "dim (Z_h) = " << dh_s.n_dofs() << std::endl
            << "Total: " << n_total_dofs << std::endl;

  std::vector<unsigned int> all_dofs(2);
  all_dofs[0] = n_dofs_up;
  all_dofs[1] = n_dofs_W;

  // Re-initialization of the vectors containing the values
  // of the degrees of freedom and of the residual.
  // Since the vectors current_xi, previous_xi, and
  // current_res are block vectors, the re-initialization
  // needs to be done on a block by block basis.  Here the
  // two blocks are simply the degrees of freedom associated
  // with the fluid domain and those associated with the
  // solid domain, respectively.
  current_xi.reinit(all_dofs);
  previous_xi.reinit(all_dofs);
  xit.reinit(all_dofs);
  xi.reinit(all_dofs);
  newton_update.reinit(all_dofs);
  current_res.reinit(all_dofs);

  // These vectors pertain only the fluid domain and are used
  // to enforce a zero-average constraint on the pressure
  // when using a direct solver.
  pressure_average.reinit(n_dofs_up);
  unit_pressure.reinit(n_dofs_up);

  {
    constraints_f.clear();
    constraints_s.clear();
    // Enforce hanging node constraints.
    DoFTools::make_hanging_node_constraints(dh_f, constraints_f);

    DoFTools::make_hanging_node_constraints(dh_s, constraints_s);

    // The strategy used to solve the problem is such that
    // one must assemble the Jacobian of the residual vector
    // using zero boundary values for the velocity.
    // The specification of the actual boundary values is given
    // done later by the "apply_current_bc" function.
    VectorTools::interpolate_boundary_values(dh_f,
                                             par.zero_boundary_map,
                                             constraints_f,
                                             ComponentMask(par.component_mask));
  }
  // The function assemble_zero_mean_value_constraints
  // deals with the enforcement of the zero-average of the
  // pressure.  In this particular example, the zero-pressure
  // average constraint is not built into the constraint
  // matrix.  The enforcement of the constraint in question
  // is placed before closing the constraint matrix simply
  // for "conceptual" reasons.  Clearly, if the enforcement
  // of the zero-average in built into the constraint matrix
  // this constraint must be built before closing the
  // constraint matrix.
  assemble_zero_mean_value_constraints();
  constraints_f.close();
  constraints_s.close();

  AffineConstraints<double> cc;
  cc.close();
  if (fe_f.has_support_points())
    {
      VectorTools::interpolate(dh_f, par.u_0, previous_xi.block(0));
      VectorTools::interpolate(dh_f,
                               ComponentSelectFunction<dim>(dim, 1., dim + 1),
                               unit_pressure);
    }
  else
    {
      VectorTools::project(dh_f, cc, quad_f, par.u_0, previous_xi.block(0));
      // Construct unit pressure
      VectorTools::project(dh_f,
                           cc,
                           quad_f,
                           ComponentSelectFunction<dim>(dim, 1., dim + 1),
                           unit_pressure);
    }

  if (fe_s.has_support_points())
    VectorTools::interpolate(dh_s, par.W_0, previous_xi.block(1));
  else
    VectorTools::project(dh_s, cc, quad_s, par.W_0, previous_xi.block(1));

  mapping = new MappingQEulerian<immersed_dim, Vector<double>, dim>(
    par.degree, dh_s, previous_xi.block(1));

  {
    BlockDynamicSparsityPattern csp(2, 2);

    csp.block(0, 0).reinit(n_dofs_up, n_dofs_up);
    csp.block(0, 1).reinit(n_dofs_up, n_dofs_W);
    csp.block(1, 0).reinit(n_dofs_W, n_dofs_up);
    csp.block(1, 1).reinit(n_dofs_W, n_dofs_W);

    csp.collect_sizes();

    Table<2, DoFTools::Coupling> coupling(dim + 1, dim + 1);
    for (unsigned int i = 0; i < dim; ++i)
      {
        coupling(i, dim) = DoFTools::always;
        coupling(dim, i) = DoFTools::always;
        for (unsigned int j = 0; j < dim; ++j)
          coupling(i, j) = DoFTools::always;
      }
    coupling(dim, dim) = DoFTools::always;

    DoFTools::make_sparsity_pattern(
      dh_f, coupling, csp.block(0, 0), constraints_f, true);
    DoFTools::make_sparsity_pattern(dh_s, csp.block(1, 1));

    sparsity.copy_from(csp);
    assemble_sparsity(*mapping);
  }
  JF.reinit(sparsity);

  // Reset boundary conditions.
  apply_current_bc(previous_xi, 0);
}


template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::assemble_sparsity(
  Mapping<immersed_dim, dim> &immersed_mapping)
{
  static Vector<double> tmp;
  tmp.reinit(n_dofs_up, true);
  FEFieldFunction<dim, Vector<double>> up_field(dh_f, tmp);

  std::vector<typename DoFHandler<dim>::active_cell_iterator> cells;
  std::vector<std::vector<Point<dim>>>                        qpoints;
  std::vector<std::vector<unsigned int>>                      maps;
  std::vector<unsigned int> dofs_f(fe_f.dofs_per_cell);
  std::vector<unsigned int> dofs_s(fe_s.dofs_per_cell);

  typename DoFHandler<immersed_dim, dim>::active_cell_iterator
    cell = dh_s.begin_active(),
    endc = dh_s.end();

  FEValues<immersed_dim, dim> fe_v(immersed_mapping,
                                   fe_s,
                                   quad_s,
                                   update_quadrature_points);

  DynamicSparsityPattern sp1(n_dofs_up, n_dofs_W);
  DynamicSparsityPattern sp2(n_dofs_W, n_dofs_up);

  for (; cell != endc; ++cell)
    {
      fe_v.reinit(cell);
      cell->get_dof_indices(dofs_s);
      up_field.compute_point_locations(fe_v.get_quadrature_points(),
                                       cells,
                                       qpoints,
                                       maps);
      for (unsigned int c = 0; c < cells.size(); ++c)
        {
          cells[c]->get_dof_indices(dofs_f);
          for (unsigned int i = 0; i < dofs_f.size(); ++i)
            for (unsigned int j = 0; j < dofs_s.size(); ++j)
              {
                sp1.add(dofs_f[i], dofs_s[j]);
                sp2.add(dofs_s[j], dofs_f[i]);
              }
        }
    }

  sparsity.block(0, 1).copy_from(sp1);
  sparsity.block(1, 0).copy_from(sp2);
}


template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::assemble_zero_mean_value_constraints()
{
  typename DoFHandler<dim, dim>::active_cell_iterator cell =
                                                        dh_f.begin_active(),
                                                      endc = dh_f.end();

  pressure_average = 0;

  FEValues<dim, dim> fe_v(fe_f, quad_f, update_values | update_JxW_values);

  std::vector<unsigned int> dofs_f(fe_f.dofs_per_cell);
  Vector<double>            local_C(fe_f.dofs_per_cell);

  unsigned int           comp_i = 0;
  std::set<unsigned int> pressure_comp;
  double                 area = 0;

  for (; cell != endc; ++cell)
    {
      local_C = 0;
      fe_v.reinit(cell);
      cell->get_dof_indices(dofs_f);
      // Compute the coefficients for
      // the integral of the pressure
      for (unsigned int i = 0; i < fe_f.dofs_per_cell; ++i)
        {
          comp_i = fe_f.system_to_component_index(i).first;
          if (comp_i == dim)
            {
              pressure_comp.insert(dofs_f[i]);
              for (unsigned int q = 0; q < quad_f.size(); ++q)
                local_C(i) += fe_v.shape_value(i, q) * fe_v.JxW(q);
            }
        }

      for (unsigned int q = 0; q < quad_f.size(); ++q)
        area += fe_v.JxW(q);

      for (unsigned int i = 0; i < fe_f.dofs_per_cell; ++i)
        pressure_average(dofs_f[i]) += local_C(i);
    }
  pressure_average /= area;
}


template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::residual(const double               t,
                                         BlockVector<double>       &residual,
                                         const BlockVector<double> &xit_,
                                         const BlockVector<double> &xi_)
{
  static BlockSparseMatrix<double> dummy;
  assemble_residual_template<double>(residual, dummy, xit_, xi_, 0, t);
}


template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::assemble_Jacobian(
  BlockVector<double>       &residual,
  BlockSparseMatrix<double> &Jacobian,
  const BlockVector<double> &xit_,
  const BlockVector<double> &xi_,
  const double               alpha,
  const double               t)
{
  assemble_residual_template<SacDouble>(
    residual, Jacobian, xit_, xi_, alpha, t);
}

template <int dim, int immersed_dim>
int
ImmersedFEM<dim, immersed_dim>::residual(const double          t,
                                         Vector<double>       &dst,
                                         const Vector<double> &src_yy,
                                         const Vector<double> &src_yp)
{
  xi  = src_yy;
  xit = src_yp;

  residual(t, current_res, xit, xi);
  dst = current_res;

  std::cout << "t = " << t << ", R: " << dst.l2_norm() << std::endl;

  return 0;
}

template <int dim, int immersed_dim>
int
ImmersedFEM<dim, immersed_dim>::setup_jacobian_prec(
  const double          t,
  const Vector<double> &src_yy,
  const Vector<double> &src_yp,
  double                alpha)
{
  xi  = src_yy;
  xit = src_yp;
  assemble_Jacobian(current_res, JF, xit, xi, alpha, t);

  try
    {
      JF_inv.initialize(JF);
    }
  catch (...)
    {
      return -1;
    }
  std::cout << "J Assembled. " << std::endl;
  return 0;
}


template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::assemble_residual_template(
  BlockVector<double>       &residual,
  BlockSparseMatrix<double> &Jacobian,
  const BlockVector<double> &xit,
  const BlockVector<double> &xi,
  const double               alpha,
  const double               t)
{
  if (mapping != NULL)
    delete mapping;

  if (par.semi_implicit == true)
    {
      if (previous_time != t)
        {
          previous_time = t;
          previous_xi   = xi;
        }
      mapping = new MappingQEulerian<immersed_dim, Vector<double>, dim>(
        par.degree, dh_s, previous_xi.block(1));
    }
  else
    mapping =
      new MappingQEulerian<immersed_dim, Vector<double>, dim>(par.degree,
                                                              dh_s,
                                                              xi.block(1));

  const bool update_Jacobian = std::is_same_v<Type, SacDouble>;

  scaling = dh_f.begin_active()->diameter();

  if (update_Jacobian == true)
    {
      Jacobian.clear();
      assemble_sparsity(*mapping);
      Jacobian.reinit(sparsity);
    }

  // Initialization of the residual.
  residual = 0;

  // Evaluation of the current values of the external force
  // and of the boundary conditions.
  par.force.set_time(t);
  compute_current_bc(t);

  // Computation of the maximum number of degrees of freedom
  // one could have on a "fluid-solid interaction cell".
  // RATIONALE: the coupling of the fluid and solid domains is
  // computed by finding each of the fluid cells that interact
  // with a given solid cell. In each "interaction instance" we
  // will be dealing with a total number of degrees of freedom
  // that is the sum of the dofs of the "current" solid cell
  // and the dofs of the "current" fluid cell in the list of
  // fluid cells interacting with the solid cell in question.
  unsigned int n_local_dofs = fe_f.dofs_per_cell + fe_s.dofs_per_cell;

  // Storage for the local dofs in the fluid and in the solid, respectively.
  std::vector<unsigned int> dofs_f(fe_f.dofs_per_cell);
  std::vector<unsigned int> dofs_s(fe_s.dofs_per_cell);

  // FEValues for the fluid.
  FEValues<dim> fe_f_v(fe_f,
                       quad_f,
                       update_values | update_gradients | update_JxW_values |
                         update_quadrature_points);

  // Number of quadrature points on fluid and solid cells, respectively.
  const unsigned int nqpf = quad_f.size();
  const unsigned int nqps = quad_s.size();

  // The local residual vector.  The largest possible size this vector is
  // n_local_dofs.
  std::vector<Type> local_res(n_local_dofs);
  std::vector<Type> local_res_extra(n_local_dofs);

  std::vector<Vector<double>> local_force(nqpf, Vector<double>(dim + 1));

  Vector<double>     local_res_double(fe_f.dofs_per_cell);
  Vector<double>     local_res_double_s(fe_s.dofs_per_cell);
  FullMatrix<double> local_jac_double(fe_f.dofs_per_cell, fe_f.dofs_per_cell);
  FullMatrix<double> local_jac_double_s(fe_s.dofs_per_cell, fe_s.dofs_per_cell);

  // Local degrees of freedom with sacado.
  // -------------------------------------
  // Since we want to solve a system of equations of the form
  // F(xi', xi, t) = 0, we need to manage the information in
  // xi' as though it were independent of the information in
  // xi. We do so by defining a vector of local degrees of
  // freedom that has a length equal to twice the total number
  // of local degrees of freedom.  This information is stored
  // in the Type vector "local_x".
  // * The first fe_f.dofs_per_cell elements of local_x contain
  //   the elements of xi' corresponding to the current fluid
  //   cell.
  // * The subsequent fe_s.dofs_per_cell elements of local_x
  //   contain the elements of xi' corresponding to the
  //   current solid cell.
  // * The subsequent fe_f.dofs_per_cell elements of local_x
  //   contain the elements of xi corresponding to the
  //   current fluid cell.
  // * The subsequent fe_s.dofs_per_cell elements of local_x
  //   contain the elements of xi corresponding to the
  //   current fluid cell.
  std::vector<Type> local_x(2 * n_local_dofs);

  // Definition of the local dependent variables for the fluid.
  std::vector<std::vector<Type>> local_ut(nqpf, std::vector<Type>(dim));
  std::vector<std::vector<Type>> local_u(nqpf, std::vector<Type>(dim));
  std::vector<Type>              local_p(nqpf);
  std::vector<Table<2, Type>>    local_grad_u(nqpf, Table<2, Type>(dim, dim));

  unsigned int comp_i = 0;

  // ------------------------------------------------------------
  // OPERATORS DEFINED OVER THE ENTIRE DOMAIN: BEGIN
  // ------------------------------------------------------------
  // ============================================================
  // We now determine the contribution to the residual due to the
  // fluid.  This is the standard Navier-Stokes component of the
  // problem.  As such, the contributions are to the equation in
  // V' and to the equation in Q'.
  // ============================================================

  // These iterators point to the first and last active cell of
  // the fluid domain.
  typename DoFHandler<dim>::active_cell_iterator cell = dh_f.begin_active(),
                                                 endc = dh_f.end();

  // Cycle over the cells of the fluid domain.
  for (; cell != endc; ++cell)
    {
      cell->get_dof_indices(dofs_f);
      fe_f_v.reinit(cell);

      par.force.vector_value_list(fe_f_v.get_quadrature_points(), local_force);

      localize(local_x, xit.block(0), xi.block(0), 0, n_local_dofs, dofs_f);

      localize_fields(
        local_ut, local_u, local_grad_u, local_p, fe_f_v, local_x);

      // Initialization of the container local_res for the current cell.
      set_to_zero(local_res);
      for (unsigned int i = 0; i < fe_f.dofs_per_cell; ++i)
        {
          comp_i = fe_f.system_to_component_index(i).first;
          for (unsigned int q = 0; q < nqpf; ++q)
            // ------------------------------------
            // Contribution to the equation in V'.
            // ------------------------------------
            if (comp_i < dim)
              {
                local_res[i] +=
                  (
                    // rho (ut - b).v
                    par.rho_f * (local_ut[q][comp_i] - local_force[q](comp_i)) *
                      fe_f_v.shape_value(i, q)
                    // - p div v
                    - local_p[q] * fe_f_v.shape_grad(i, q)[comp_i]) *
                  fe_f_v.JxW(q);
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    local_res[i] +=
                      (
                        // T_{f} . grad v; T_{f} = 2 \eta (1/2) (L + L^{T})
                        par.eta_f *
                          (local_grad_u[q](comp_i, d) +
                           local_grad_u[q](d, comp_i)) *
                          fe_f_v.shape_grad(i, q)[d] +
                        (par.rho_f * local_grad_u[q](comp_i, d) *
                         local_u[q][d] * // rho (u. nabla u) . v
                         fe_f_v.shape_value(i, q))) *
                      fe_f_v.JxW(q);
                  }
              }
            else
              // ------------------------------------
              // Contribution to the equation in Q'.
              // ------------------------------------
              {
                for (unsigned int d = 0; d < dim; ++d)
                  // - q div u
                  local_res[i] += -local_grad_u[q](d, d) *
                                  fe_f_v.shape_value(i, q) * fe_f_v.JxW(q);
              }
        }
      // Now the contribution to the residual due to the current cell
      // is assembled into the global system's residual.
      apply_constraints(local_res, local_x, dofs_f);
      distribute(
        residual.block(0), JF.block(0, 0), local_res, dofs_f, 0, alpha);
    }
  // ------------------------------------------------------------
  // OPERATORS DEFINED OVER ENTIRE: END
  // ------------------------------------------------------------


  // ------------------------------------------------------------
  // OPERATORS DEFINED OVER THE IMMERSED DOMAIN: BEGIN
  // ------------------------------------------------------------
  // All but one of the operators defined over the immersed domain pertain
  // to the interaction between solid and fluid.  The one contribution that does
  // not pertain to this interaction is assembled last.  With this in mind, we
  // distinguish two orders or organization.
  //
  // FIRST: we have a cycle over the cells of the immersed domain.  For
  //        each cell of the immersed domain we determine the cells in the
  //        fluid domain interacting with the cell in question.  Then we cycle
  //        over each of the fluid cell.
  // SECOND: The operators defined over the immersed domain contribute to
  //         all three of the equations forming the problem.  We group
  //         the operators in question by equation.  Specifically, we
  //         first deal with the terms that contribute to the equation in
  //         V', then we deal with the terms that contribute to Q',
  //         and finally we deal with the terms that contribute to Y'.
  // NOTE: In the equation in Y' there is contribution that does not arise
  //       from the interaction of solid and fluid.

  // Setting up the infrastructure to store the information
  // needed to characterize the fluid-solid interaction.

  // This is a field containing the values of velocity and pressure.
  FEFieldFunction<dim, Vector<double>> up_field(dh_f, xi.block(0));

  // Containers needed to store the information pertaining to the interaction
  // of the current solid cell with the corresponding set of fluid cells that
  // happen to contain the quadrature points of the solid cell in question.
  std::vector<typename DoFHandler<dim>::active_cell_iterator> fluid_cells;
  std::vector<std::vector<Point<dim>>>                        fluid_qpoints;
  std::vector<std::vector<unsigned int>>                      fluid_maps;

  // Local storage of the
  // Wt: velocity in the solid
  // W:  displacement in the solid
  // div_Wt: divergence of the velocity in the solid
  // F: deformation gradient in the solid
  // F_inv: inverse of the deformation gradient
  // F_dot: material time derivative of the deformation gradient.
  // J: Jacobian of the deformation gradient
  std::vector<std::vector<Type>> local_Wt(nqps, std::vector<Type>(dim));
  std::vector<std::vector<Type>> local_W(nqps, std::vector<Type>(dim));
  std::vector<Type>              local_div_Wt(nqps);
  std::vector<Table<2, Type>>    local_F(nqps, Table<2, Type>(dim, dim));
  std::vector<Table<2, Type>>    local_F_inv(nqps, Table<2, Type>(dim, dim));
  std::vector<Table<2, Type>>    local_F_dot(nqps, Table<2, Type>(dim, dim));
  std::vector<Type>              local_J(nqps);

  // This information is used in finding what fluid cell contain the solid
  // domain at the current time.
  FEValues<immersed_dim, dim> fe_v_s_mapped(*mapping,
                                            fe_s,
                                            quad_s,
                                            update_quadrature_points);

  // FEValues needed to carry out integrations over the solid domain.
  FEValues<immersed_dim, dim> fe_v_s(fe_s,
                                     quad_s,
                                     update_quadrature_points | update_values |
                                       update_gradients | update_JxW_values);


  // Iterators pointing to the beginning and end cells of the active
  // triangulation for the solid domain.
  typename DoFHandler<immersed_dim, dim>::active_cell_iterator
    cell_s = dh_s.begin_active(),
    endc_s = dh_s.end();

  // -----------------------------------------------
  // Cycle over the cells of the solid domain: BEGIN
  // -----------------------------------------------
  for (; cell_s != endc_s; ++cell_s)
    {
      fe_v_s_mapped.reinit(cell_s);
      fe_v_s.reinit(cell_s);
      cell_s->get_dof_indices(dofs_s);

      // Localization of the current independent variables
      // pertaining to the solid.
      localize(local_x,
               xit.block(1),
               xi.block(1),
               fe_f.dofs_per_cell, // This is the inner
               // offset, NOT the
               // dimension of the
               // vector
               n_local_dofs,
               dofs_s);

      // Construction of the values at the quadrature points
      // of the current solid cell of the dependent
      // variables in the
      // solid, namely,
      // Wt, W, F, Ft,
      // Finv, J.
      localize_fields(local_Wt,
                      local_W,
                      local_F,
                      local_F_dot,
                      local_F_inv,
                      local_J,
                      fe_v_s,
                      local_x);

      // Coupling between fluid and solid.
      // Identification of the fluid cells containing the
      // quadrature points on the current solid cell.
      up_field.compute_point_locations(fe_v_s_mapped.get_quadrature_points(),
                                       fluid_cells,
                                       fluid_qpoints,
                                       fluid_maps);

      local_force.resize(nqps);
      par.force.vector_value_list(fe_v_s_mapped.get_quadrature_points(),
                                  local_force);


      // Cycle over all of the fluid cells that happen to contain some of the
      // the quadrature points of the current solid cell.
      for (unsigned int c = 0; c < fluid_cells.size(); ++c)
        {
          fluid_cells[c]->get_dof_indices(dofs_f);

          // Local FEValues of the
          // fluid
          Quadrature<dim> local_quad(fluid_qpoints[c]);

          FEValues<dim> local_fe_f_v(fe_f,
                                     local_quad,
                                     update_values | update_gradients |
                                       update_JxW_values);
          local_fe_f_v.reinit(fluid_cells[c]);


          // Construction of the values at the quadrature points
          // of the current solid cell of the dependent
          // variables in the
          // fluid, namely,
          // u, ut, grad_u, p.
          local_u.resize(local_quad.size(), std::vector<Type>(dim));
          local_ut.resize(local_quad.size(), std::vector<Type>(dim));
          local_grad_u.resize(local_quad.size(), Table<2, Type>(dim, dim));
          local_p.resize(local_quad.size());

          localize(local_x, xit.block(0), xi.block(0), 0, n_local_dofs, dofs_f);

          localize_fields(
            local_ut, local_u, local_grad_u, local_p, local_fe_f_v, local_x);

          // ============================================================
          // Equation in V': Here we assemble all of the terms in the
          //                 equation in V' that are defined over B.
          // ------------------------------------------------------------
          // Equation in Q': Here we assemble all of the terms in the
          //                 equation in Q' that are defined over B.
          //                 There are two such terms, both pertaining to
          //                 the solution of the compressible case.
          //                 These terms concern the removal of the
          //                 incompressibility condition over B and the
          //                 construction of a penalty term specifying
          //                 the value of the pressure over B.
          // ------------------------------------------------------------
          // Equation in Y': Here we assemble all of the terms in the
          //                 equation in Y' that involve the velocity u.
          // ============================================================
          // NOTE: Since the FEValues pertaining to the equations in V'
          //       and Q' are grouped together, the terms contributing
          //       to the equations in V' and Q', all of these terms
          //       are assembled in a single cycle over the dofs of the
          //       current fluid cell.
          // ============================================================


          // ****************************************************
          // Equation in V' and equation in Q'
          // initialization of residual
          // ****************************************************
          set_to_zero(local_res);
          // ****************************************************
          // Equation in V', Equation in Q'
          // begin cycle over fluid dofs
          // ****************************************************
          for (unsigned int i = 0; i < fe_f.dofs_per_cell; ++i)
            {
              comp_i = fe_f.system_to_component_index(i).first;

              if (comp_i < dim) // Equation in V'
                for (unsigned int q = 0; q < local_quad.size(); ++q)
                  {
                    // Quadrature point on the *mapped* solid (Bt)
                    unsigned int &qs = fluid_maps[c][q];

                    // If the mass density over B is different from that of the
                    // fluid, then assemble the appropriate terms.
                    if ((par.same_density == false) ||
                        (par.solid_is_compressible == true))
                      {
                        local_res[i] += // (rho_s-J*rho_f) (ut - b) . v
                          (par.rho_s - local_J[qs] * par.rho_f) *
                          (local_ut[q][comp_i] - local_force[qs](comp_i)) *
                          local_fe_f_v.shape_value(i, q) * fe_v_s.JxW(qs);

                        for (unsigned int d = 0; d < dim;
                             ++d) // Convected term.
                          local_res[i] +=
                            // Solid
                            ((par.rho_s * local_grad_u[q](comp_i, d) *
                                local_Wt[qs][d]
                              // Fluid
                              - local_J[qs] * par.rho_f *
                                  local_grad_u[q](comp_i, d) * local_u[q][d]) *
                             // Test
                             // function
                             local_fe_f_v.shape_value(i, q) * fe_v_s.JxW(qs));
                      }

                    // If compressible, delete the contribution of the pressure
                    // over B
                    if (par.solid_is_compressible == true)
                      local_res[i] += // J p div v
                        local_J[qs] * local_p[q] *
                        local_fe_f_v.shape_grad(i, q)[comp_i] * fe_v_s.JxW(qs);

                    // P is the contribution to the first Piola stress of the
                    // elastic part of the behavior.
                    Table<2, Type> P = piola(local_F[qs]);

                    // Contribution due to the elastic component
                    // of the stress response function in the solid.
                    for (unsigned int l = 0; l < dim; ++l)
                      for (unsigned int m = 0; m < dim; ++m)
                        local_res[i] += // P F^{T} . grad_x v
                          P(comp_i, l) * local_F[qs](m, l) *
                          local_fe_f_v.shape_grad(i, q)[m] * fe_v_s.JxW(qs);

                    // Contribution due to the viscous component
                    // of the stress response function in the solid.
                    // Note: if the viscosity of the solid is equal to that of
                    // the fluid
                    //       this contribution has already been assembled.
                    if (par.same_viscosity == false)
                      for (unsigned int d = 0; d < dim; ++d)
                        local_res[i] += // J (eta_s - eta_f) T_f . grad_x v
                          local_J[qs] * (par.eta_s - par.eta_f) *
                          (local_grad_u[q](comp_i, d) +
                           local_grad_u[q](d, comp_i)) *
                          local_fe_f_v.shape_grad(i, q)[d] * fe_v_s.JxW(qs);
                  }
              else // Equation in Q'
                {
                  if (par.solid_is_compressible) // Only when the solid is
                                                 // compressible
                    {
                      for (unsigned int q = 0; q < local_quad.size(); ++q)
                        {
                          // Quadrature point on the *mapped* solid (Bt)
                          unsigned int &qs = fluid_maps[c][q];

                          for (unsigned int d = 0; d < dim; ++d)
                            // First "subtract" the contribution due to div u
                            // over B
                            local_res[i] += // + q div u
                              local_J[qs] * local_grad_u[q](d, d) *
                              local_fe_f_v.shape_value(i, q) * fe_v_s.JxW(qs);

                          // Second add penalty on the pressure over B
                          Type ps = 0;
                          if (par.pressure_constant != 0)
                            {
                              // P is the contribution to the first Piola stress
                              // of the elastic part of the behavior.
                              Table<2, Type> P       = piola(local_F[qs]);
                              Type           TraceTs = 0;
                              for (unsigned int d = 0; d < dim; ++d)
                                {
                                  TraceTs +=
                                    2 * par.eta_s * local_grad_u[q](d, d);

                                  for (unsigned int e = 0; e < dim; ++e)
                                    ps += P(d, e) * local_F[qs](d, e);
                                }
                              ps /= local_J[qs];
                              ps += TraceTs;
                              ps /= -dim;
                            }

                          local_res[i] += // + q (p-c*ps)
                            -local_J[qs] *
                            (local_p[q] - ps * par.pressure_constant) *
                            local_fe_f_v.shape_value(i, q) * fe_v_s.JxW(qs);
                        }
                    }
                }
            }

          // ****************************************************
          // Equation in V' and equation in Q'
          // add to global residual
          // ****************************************************
          apply_constraints(local_res, local_x, dofs_f);
          distribute(residual, JF, local_res, dofs_f, dofs_s, alpha);
          // ****************************************************
          // Equation in V': COMPLETED
          // Equation in Q': COMPLETED
          // Equation in Y': NOT YET COMPLETED
          // ****************************************************


          // ****************************************************
          // Equation in Y'
          // initialization of residual
          // ****************************************************
          set_to_zero(local_res);
          //	  set_to_zero(local_res_extra);

          // ****************************************************
          // Equation in Y'
          // begin cycle over solid dofs
          // ****************************************************
          for (unsigned int i = 0; i < fe_s.dofs_per_cell; ++i)
            {
              unsigned int wi = i + fe_f.dofs_per_cell;
              comp_i          = fe_s.system_to_component_index(i).first;
              for (unsigned int q = 0; q < local_quad.size(); ++q)
                {
                  unsigned int &qs = fluid_maps[c][q];
                  /*
// ADDED FROM HERE
               // Compute the
               // Piola stress
               // associated with
               // the given test
               // function. This
               // is the exact
               // transpose of the
               // equation in V'
      Table<2,Type> Fv(dim, dim);
      for(unsigned int d=0; d<dim; ++d)
        Fv(comp_i, d) = ( comp_i == d ? 1 : 0) +
            fe_v_s.shape_grad(i,qs)[d];
      Table<2,Type>  Pv = piola(Fv);

               // Contribution due
               // to the elastic
               // component of the
               // stress response
               // function in the
               // solid.
          for(unsigned int l=0; l<dim; ++l )
            for(unsigned int m=0; m<dim; ++m )
             local_res[wi] += // P[y] F^{T} . grad_x u
               Pv(comp_i,l)*
               local_F[qs](m,l)*
               local_grad_u[q](comp_i,m)*
               fe_v_s.JxW(qs);
// TO HERE
*/
                  local_res[wi] += // - rhos u . y
                    -par.rho_s * local_u[q][comp_i] *
                    fe_v_s.shape_value(i, qs) * fe_v_s.JxW(qs);

                  // 		  if(par.semi_implicit == false)
                  // 		    for(unsigned int j = 0; j<dim; ++j)
                  // 		      {
                  // 		    	local_res_extra[wi] += (
                  // 			  -par.rho_s*local_grad_u[q](comp_i,j)
                  // 			  *local_W[qs][j]
                  // 			  *fe_v_s.shape_value(i,qs)
                  // 			)*fe_v_s.JxW(qs);
                  // 		      }
                }
            }

          // ****************************************************
          // Equation in Y'
          // add to global residual
          // ****************************************************
          apply_constraints(local_res, local_x, dofs_f);
          distribute(residual, JF, local_res, dofs_f, dofs_s, alpha);

          // 	  if(update_Jacobian && (par.semi_implicit == false) )
          // 	    {
          // 	      const std::vector<SacDouble> *lres =
          // 		reinterpret_cast<const
          // std::vector<SacDouble>*>(&local_res_extra); distribute_extra(JF,
          // *lres, dofs_s, alpha);
          // 	    }
          // ****************************************************
          // Equation in V': COMPLETED
          // Equation in Q': COMPLETED
          // Equation in Y': COMPLETED
          // ****************************************************
        }

      // ------------------------------------------------------------
      // Equation in Y': Here we assemble all of the terms in the
      //                 equation in Y' that involve w_dot.
      // As always, we start by initializing the contribution to the
      // local residual.
      set_to_zero(local_res);

      // begin cycle over solid dofs
      for (unsigned int i = 0; i < fe_s.dofs_per_cell; ++i)
        {
          comp_i          = fe_s.system_to_component_index(i).first;
          unsigned int wi = i + fe_f.dofs_per_cell;
          for (unsigned int qs = 0; qs < nqps; ++qs)
            {
              /*
// ADDED FROM HERE
               // Compute the
               // Piola stress
               // associated with
               // the given test
               // function. This
               // is the purely
               // elastic part
        Table<2,Type> Fv(dim, dim);
        for(unsigned int d=0; d<dim; ++d)
    Fv(comp_i, d) = ( comp_i == d ? 1 : 0) +
        fe_v_s.shape_grad(i,qs)[d];
        Table<2,Type>  Pv = piola(Fv);

               // Contribution due
               // to the elastic
               // component of the
               // stress response
               // function in the
               // solid.
        for(unsigned int l=0; l<dim; ++l )
    local_res[wi] += // -P[v] . F_dot
      - Pv(comp_i,l)*
      local_F_dot[qs](comp_i,l)*
      fe_v_s.JxW(qs);
// TO HERE
*/
              local_res[wi] += // rho_s Wt . Y
                par.rho_s * local_Wt[qs][comp_i] * fe_v_s.shape_value(i, qs) *
                fe_v_s.JxW(qs);
            }
        }
      // As always, now assemble the contribution just computed into the
      // global residual.
      distribute(residual.block(1),
                 JF.block(1, 1),
                 local_res,
                 dofs_s,
                 fe_f.dofs_per_cell,
                 alpha);

    } // Cycle over the cells of the solid domain: END

  // ------------------------------------------------------------
  // OPERATORS DEFINED OVER THE IMMERSED DOMAIN: END
  // ------------------------------------------------------------
}


template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::localize_fields(
  std::vector<std::vector<Type>> &local_ut,
  std::vector<std::vector<Type>> &local_u,
  std::vector<Table<2, Type>>    &local_grad_u,
  std::vector<Type>              &local_p,
  const FEValues<dim>            &fe_f_v,
  const std::vector<Type>        &local_x) const
{
  set_to_zero(local_ut);
  set_to_zero(local_u);
  set_to_zero(local_grad_u);
  set_to_zero(local_p);

  const unsigned int n_local_dofs = fe_f.dofs_per_cell + fe_s.dofs_per_cell;

  const Quadrature<dim> &quad = fe_f_v.get_quadrature();
  // Definition of the dependent
  // variables local_u and local_p as
  // a function of the the
  // independent variables
  // local_xin1.
  unsigned int comp_i = 0;
  for (unsigned int i = 0; i < fe_f.dofs_per_cell; ++i)
    {
      comp_i = fe_f.system_to_component_index(i).first;
      if (comp_i < dim)
        for (unsigned int q = 0; q < quad.size(); ++q)
          {
            local_ut[q][comp_i] += local_x[i] * fe_f_v.shape_value(i, q);
            local_u[q][comp_i] +=
              local_x[i + n_local_dofs] * fe_f_v.shape_value(i, q);

            for (unsigned int j = 0; j < dim; ++j)
              local_grad_u[q](comp_i, j) +=
                fe_f_v.shape_grad(i, q)[j] * local_x[i + n_local_dofs];
          }
      else
        {
          for (unsigned int q = 0; q < quad.size(); ++q)
            local_p[q] += fe_f_v.shape_value(i, q) * local_x[i + n_local_dofs];
        }
    }
}


template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::localize_fields(
  std::vector<std::vector<Type>>    &local_Wt,
  std::vector<std::vector<Type>>    &local_W,
  std::vector<Table<2, Type>>       &local_F,
  std::vector<Table<2, Type>>       &local_F_dot,
  std::vector<Table<2, Type>>       &local_F_inv,
  std::vector<Type>                 &local_J,
  const FEValues<immersed_dim, dim> &fe_v_s,
  const std::vector<Type>           &local_x) const
{
  // Initialization of local_Wt, local_W, local_F
  set_to_zero(local_Wt);
  set_to_zero(local_W);
  set_to_zero(local_F);
  set_to_zero(local_F_dot);
  set_to_zero(local_F_inv);
  set_to_zero(local_J);

  const unsigned int n_local_dofs = fe_f.dofs_per_cell + fe_s.dofs_per_cell;

  const Quadrature<dim> &quad = fe_v_s.get_quadrature();
  // Definition of the dependent variables local_u and local_p
  // as a function of the the
  // independent variables
  // local_xin1.
  unsigned int comp_i = 0;

  for (unsigned int q = 0; q < quad.size(); ++q)
    {
      for (unsigned int i = 0; i < fe_s.dofs_per_cell; ++i)
        {
          comp_i          = fe_s.system_to_component_index(i).first;
          unsigned int wi = i + fe_f.dofs_per_cell;

          local_Wt[q][comp_i] += local_x[wi] * fe_v_s.shape_value(i, q);
          local_W[q][comp_i] +=
            local_x[wi + n_local_dofs] * fe_v_s.shape_value(i, q);

          for (unsigned int j = 0; j < dim; ++j)
            {
              local_F[q](comp_i, j) +=
                fe_v_s.shape_grad(i, q)[j] * local_x[wi + n_local_dofs];
              local_F_dot[q](comp_i, j) +=
                fe_v_s.shape_grad(i, q)[j] * local_x[wi];
            }
        }
      for (unsigned int d = 0; d < dim; ++d)
        local_F[q](d, d) += 1;
      Table<2, Type> &F = local_F[q];
      local_F_inv[q]    = inverse(F);
      local_J[q]        = jacobian(F);
    }
}

template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::run()
{
  // Initialization of the time step counter and
  // of the corresponding values of time.
  unsigned int time_step = 1;
  double       t         = par.dt;

  // 				     // Initialization of the initial conditions to ensure
  // 				     // the zero pressure average condition.
  // previous_xi.block(0).add(-(pressure_average*previous_xi.block(0)),
  // 			    unit_pressure);

  // Initialization of the current state of the system.
  // The initial current state is set equal to the initial
  // state.
  current_xi    = previous_xi;
  previous_time = 0;

  // Initialization of the state of the boolean variable
  // responsible to keep track of the requirement that the
  // system's Jacobian be updated.
  bool update_Jacobian = true;

  Vector<double> solution(n_dofs());

  if (par.use_sundials)
    {
      SUNDIALS::IDA<Vector<double>> ida(par.dae_data);

      ida.reinit_vector = [&](Vector<double> &v) { v.reinit(n_dofs()); };

      ida.residual = [&](const double          current_time,
                         const Vector<double> &y,
                         const Vector<double> &y_dot,
                         Vector<double>       &dst) {
        this->residual(current_time, dst, y, y_dot);
      };

      ida.setup_jacobian = [&](const double          current_time,
                               const Vector<double> &y,
                               const Vector<double> &y_dot,
                               const double          alpha) {
        this->setup_jacobian_prec(current_time, y, y_dot, alpha);
      };

      ida.solve_with_jacobian = [&](const Vector<double> &rhs,
                                    Vector<double>       &dst,
                                    const double) { JF_inv.vmult(dst, rhs); };

      ida.output_step = [&](const double          current_time,
                            const Vector<double> &sol,
                            const Vector<double> &,
                            const unsigned int step_number) {
        static double previous_output_time = current_time;
        const double  output_dt = current_time - previous_output_time;
        this->output_step(current_time, sol, step_number, output_dt);
        previous_output_time = current_time;
      };

      ida.differential_components = [&]() {
        IndexSet differential_indices(n_dofs());
        differential_indices.add_range(0, n_dofs_u);
        differential_indices.add_range(n_dofs_up, n_total_dofs);
        return differential_indices;
      };

      Vector<double> solution_dot(n_dofs());
      solution     = previous_xi;
      solution_dot = 0;

      ida.solve_dae(solution, solution_dot);
      current_xi  = solution;
      previous_xi = solution;
    }
  else
    {
      solution = previous_xi;
      output_step(0.0, solution, 0, par.dt);

      // The overall cycle over time begins here.
      for (; t <= par.T; t += par.dt, ++time_step)
        {
          // Initialization of two counters for the monitoring of
          // progress of the nonlinear solver.
          unsigned int nonlin_iter       = 0;
          unsigned int outer_nonlin_iter = 0;

          // 				    // The state of the system is updated to reflect the
          // 				    // boundary conditions at the current time.
          // apply_current_bc(current_xi, t);

          // The nonlinear solver iteration cycle begins here.
          while (true)
            {
              // We view our system of equations to be of the following
              // form: F(xi', xi, t) = 0, xi(t0) = xi0.  We do not assume
              // that |dF/dxi'| != 0.  We structure our calculation as
              // as it is needed for the adoption of the IDA library,
              // part of the Sundials.
              // If implementing an implicit Euler solution method, we
              // define the xi' vector as the finite difference approx of xit
              // and the xi vector as the current_xi vector.
              xit = current_xi;
              xit -= previous_xi;
              xit /= par.dt; // Implicit Euler scheme.
              xi = current_xi;

              if (update_Jacobian == true)
                {
                  assemble_Jacobian(current_res, JF, xit, xi, 1. / par.dt, t);

                  JF_inv.initialize(JF);
                  update_Jacobian = par.update_jacobian_continuously;
                }
              else
                residual(t, current_res, xit, xi);

              const double res_norm = current_res.l2_norm();

              if (std::fabs(res_norm) < 1e-10)
                {
                  std::printf(
                    " Step %03d, Res:  %-16.3e (converged in %d iterations)\n\n",
                    time_step,
                    res_norm,
                    nonlin_iter);
                  break; // Break of the while cycle ... after this a time
                         // advancement happens.
                }
              else
                {
                  std::cout << nonlin_iter << ": " << res_norm << std::endl;
                  current_res *= -1;
                  JF_inv.vmult(newton_update, current_res);
                  current_xi += newton_update;
                  if (res_norm > 1e-2)
                    update_Jacobian = true;
                }

              ++nonlin_iter;
              if (nonlin_iter == 15)
                {
                  update_Jacobian = true;
                  nonlin_iter     = 0;
                  outer_nonlin_iter++;
                  std::printf(
                    "   %-16.3e (not converged in 15 iterations. Step %d)\n\n",
                    res_norm,
                    outer_nonlin_iter);
                }

              if (outer_nonlin_iter > 3)
                {
                  std::cerr
                    << "Warning: nonlinear solver did not converge after "
                    << outer_nonlin_iter << " outer cycles at time step "
                    << time_step << "; continuing to the next time step."
                    << std::endl;
                  break;
                }

            } // The nonlinear solver iteration cycle ends here.
          previous_xi = current_xi;
          solution    = current_xi;
          output_step(t, solution, time_step, par.dt);
          update_Jacobian = par.update_jacobian_continuously;

        } // End of the cycle over time.
    }
}



template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::output_step(const double          t,
                                            const Vector<double> &solution,
                                            const unsigned int    step,
                                            const double          h)
{
  const std::string fluid_filename =
    par.output_name + "-fluid-" + Utilities::int_to_string(step, 5) + ".vtu";
  const std::string solid_filename =
    par.output_name + "-solid-" + Utilities::int_to_string(step, 5) + ".vtu";
  const std::string fluid_pvd_entry =
    std::filesystem::path(fluid_filename).filename().string();
  const std::string solid_pvd_entry =
    std::filesystem::path(solid_filename).filename().string();

  std::cout << "Time " << t << ", Step " << step << ", dt = " << h << std::endl;
  xi = solution;

  global_info_file << t << " ";
  {
    std::vector<std::string> joint_solution_names(dim, "v");
    joint_solution_names.push_back("p");
    DataOut<dim> data_out;
    data_out.attach_dof_handler(dh_f);
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
      component_interpretation(
        dim + 1, DataComponentInterpretation::component_is_part_of_vector);
    component_interpretation[dim] =
      DataComponentInterpretation::component_is_scalar;

    data_out.add_data_vector(xi.block(0),
                             joint_solution_names,
                             DataOut<dim>::type_dof_data,
                             component_interpretation);
    data_out.build_patches();
    std::ofstream output(fluid_filename.c_str());
    data_out.write_vtu(output);
  }
  {
    std::vector<std::string> joint_solution_names(dim, "W");
    DataOut<dim>             data_out;
    data_out.attach_dof_handler(dh_s);
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
      component_interpretation(
        dim, DataComponentInterpretation::component_is_part_of_vector);

    data_out.add_data_vector(xi.block(1),
                             joint_solution_names,
                             DataOut<dim>::type_dof_data,
                             component_interpretation);
    data_out.build_patches(*mapping);
    std::ofstream output(solid_filename.c_str());
    data_out.write_vtu(output);
  }
  fluid_pvd_records.emplace_back(t, fluid_pvd_entry);
  solid_pvd_records.emplace_back(t, solid_pvd_entry);
  {
    std::ofstream pvd_output((par.output_name + "-fluid.pvd").c_str());
    pvd_output << "<?xml version=\"1.0\"?>\n"
               << "<VTKFile type=\"Collection\" version=\"0.1\" "
               << "byte_order=\"LittleEndian\">\n"
               << "  <Collection>\n";
    for (const auto &record : fluid_pvd_records)
      pvd_output << "    <DataSet timestep=\"" << record.first
                 << "\" group=\"\" part=\"0\" file=\"" << record.second
                 << "\"/>\n";
    pvd_output << "  </Collection>\n</VTKFile>\n";
  }
  {
    std::ofstream pvd_output((par.output_name + "-solid.pvd").c_str());
    pvd_output << "<?xml version=\"1.0\"?>\n"
               << "<VTKFile type=\"Collection\" version=\"0.1\" "
               << "byte_order=\"LittleEndian\">\n"
               << "  <Collection>\n";
    for (const auto &record : solid_pvd_records)
      pvd_output << "    <DataSet timestep=\"" << record.first
                 << "\" group=\"\" part=\"0\" file=\"" << record.second
                 << "\"/>\n";
    pvd_output << "  </Collection>\n</VTKFile>\n";
  }
  {
    // Assemble in and out flux
    typename DoFHandler<dim, dim>::active_cell_iterator cell =
                                                          dh_f.begin_active(),
                                                        endc = dh_f.end();
    QGauss<dim - 1>             face_quad(par.degree + 2);
    FEFaceValues<dim, dim>      fe_v(fe_f,
                                face_quad,
                                update_values | update_JxW_values |
                                  update_normal_vectors);
    std::vector<Vector<double>> local_vp(face_quad.size(),
                                         Vector<double>(dim + 1));
    double                      flux = 0;
    for (; cell != endc; ++cell)
      for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
        if (cell->face(f)->at_boundary())
          {
            fe_v.reinit(cell, f);
            fe_v.get_function_values(xi.block(0), local_vp);
            const auto &normals = fe_v.get_normal_vectors();
            for (unsigned int q = 0; q < face_quad.size(); ++q)
              {
                Point<dim> vq;
                for (unsigned int d = 0; d < dim; ++d)
                  vq[d] = local_vp[q](d);

                flux += (vq * normals[q]) * fe_v.JxW(q);
              }
          }
    global_info_file << flux << " ";
  }
  {
    // Compute area of the solid, and
    // location of its center of mass
    typename DoFHandler<dim, dim>::active_cell_iterator cell =
                                                          dh_s.begin_active(),
                                                        endc = dh_s.end();
    FEValues<dim, dim>          fe_v(*mapping,
                            fe_s,
                            quad_s,
                            update_JxW_values | update_quadrature_points);
    std::vector<Vector<double>> local_X(quad_s.size(), Vector<double>(dim + 1));
    double                      area = 0;
    Point<dim>                  center;
    for (; cell != endc; ++cell)
      {
        fe_v.reinit(cell);
        const std::vector<Point<dim>> &qpoints = fe_v.get_quadrature_points();
        for (unsigned int q = 0; q < quad_s.size(); ++q)
          {
            area += fe_v.JxW(q);
            center += fe_v.JxW(q) * qpoints[q];
          }
      }
    center /= area;
    global_info_file << area << " ";
    global_info_file << center << std::endl;
  }
}

template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::localize(std::vector<Type>    &local_x,
                                         const Vector<double> &global_xt,
                                         const Vector<double> &global_x,
                                         const unsigned int    inner_offset,
                                         const unsigned int    outer_offset,
                                         const std::vector<unsigned int> &dofs)

{
  bool update_Jacobian = is_sacado(local_x[0]);

  Assert(local_x.size() == 2 * outer_offset,
         ExcDimensionMismatch(local_x.size(), 2 * outer_offset));
  Assert(dofs.size() + inner_offset <= outer_offset,
         ExcMessage("Wrong dimensions..."));

  for (unsigned int i = 0; i < dofs.size(); ++i)
    {
      unsigned int wi = i + inner_offset;

      local_x[wi]                = global_xt(dofs[i]);
      local_x[wi + outer_offset] = global_x(dofs[i]);

      if (update_Jacobian == true)
        {
          std::vector<SacDouble> &local_x_sac =
            reinterpret_cast<std::vector<SacDouble> &>(local_x);
          local_x_sac[wi].diff(wi, 2 * outer_offset);
          local_x_sac[wi + outer_offset].diff(wi + outer_offset,
                                              2 * outer_offset);
        }
    }
}


template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::set_to_zero(Type &v) const
{
  v = 0;
}

template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::set_to_zero(std::vector<Type> &v) const
{
  for (unsigned int i = 0; i < v.size(); ++i)
    set_to_zero(v[i]);
}

template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::set_to_zero(Table<2, Type> &v) const
{
  for (unsigned int i = 0; i < v.size()[0]; ++i)
    for (unsigned int j = 0; j < v.size()[1]; ++j)
      set_to_zero(v(i, j));
}

template <int dim, int immersed_dim>
template <class Type>
Table<2, Type>
ImmersedFEM<dim, immersed_dim>::piola(const Table<2, Type> &F) const
{
  double mu = 20;
  double nu = 0.3;

  // Piola-Kirchhoff response function.
  Table<2, Type> P(dim, dim);
  Table<2, Type> Finv = inverse(F);

  if (par.solid_is_compressible == false)
    {
      // Classical incompressible Neo-Hookean
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          P(i, j) = mu * (F(i, j) - Finv(j, i));
    }
  else
    {
      // Compressible neo-Hookean with no residual stress
      Type   J    = jacobian(F);
      double beta = nu / (1 - 2 * nu);

      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          P(i, j) = mu * (F(i, j) - std::pow(J, -2.0 * beta) * Finv(j, i));
    }

  // for(unsigned int i=0; i<dim; ++i)
  //   for(unsigned int j=0; j<dim; ++j)
  //     P(i,j) = mu*F(i,j);
  return P;
}

template <int dim, int immersed_dim>
template <class Type>
Table<2, Type>
ImmersedFEM<dim, immersed_dim>::deviatoric(const Table<2, Type> &P,
                                           const Table<2, Type> &F,
                                           const Table<2, Type> &Finv) const
{
  Table<2, Type> Pd(dim, dim);
  Type           Ps = spherical(P, F);

  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      Pd(i, j) = (P(i, j) - Ps * Finv(j, i));
  return Pd;
}

template <int dim, int immersed_dim>
template <class Type>
Type
ImmersedFEM<dim, immersed_dim>::spherical(const Table<2, Type> &P,
                                          const Table<2, Type> &F) const
{
  Type Ps = 0;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      Ps += 1. / (dim)*P(i, j) * F(i, j);
  //
  Ps = 0;
  return Ps;
}


template <int dim, int immersed_dim>
template <class Type>
Type
ImmersedFEM<dim, immersed_dim>::jacobian(const Table<2, Type> &F) const
{
  Type J = 0;
  switch (dim)
    {
      case 2:
        J = F(0, 0) * F(1, 1) - F(0, 1) * F(1, 0);
        break;
      case 3:
        J = F(0, 0) * F(1, 1) * F(2, 2) - F(0, 0) * F(1, 2) * F(2, 1) +
            F(1, 0) * F(2, 1) * F(0, 2) - F(1, 0) * F(0, 1) * F(2, 2) +
            F(2, 0) * F(0, 1) * F(1, 2) - F(2, 0) * F(1, 1) * F(0, 2);

        break;
      default:
        Assert(false, ExcInternalError());
        break;
    }
  if (J <= 0)
    std::cout << "J = " << J << " ... Ouch!" << std::endl;
  return J;
}


template <int dim, int immersed_dim>
template <class Type>
Table<2, Type>
ImmersedFEM<dim, immersed_dim>::inverse(const Table<2, Type> &F) const
{
  Table<2, Type> Finv(dim, dim);
  Type           Jinv = 1. / jacobian(F);
  switch (dim)
    {
      case 2:
        Finv[0][0] = Jinv * (F[1][1]);
        Finv[0][1] = Jinv * (-F[0][1]);
        Finv[1][0] = Jinv * (-F[1][0]);
        Finv[1][1] = Jinv * (F[0][0]);

        break;
      case 3:
        Finv[0][0] = Jinv * (F[1][1] * F[2][2] - F[1][2] * F[2][1]);
        Finv[0][1] = Jinv * (-F[0][1] * F[2][2] + F[0][2] * F[2][1]);
        Finv[0][2] = Jinv * (F[0][1] * F[1][2] - F[0][2] * F[1][1]);
        Finv[1][0] = Jinv * (F[2][0] * F[1][2] - F[1][0] * F[2][2]);
        Finv[1][1] = Jinv * (-F[2][0] * F[0][2] + F[0][0] * F[2][2]);
        Finv[1][2] = Jinv * (F[1][0] * F[0][2] - F[0][0] * F[1][2]);
        Finv[2][0] = Jinv * (-F[2][0] * F[1][1] + F[1][0] * F[2][1]);
        Finv[2][1] = Jinv * (F[2][0] * F[0][1] - F[0][0] * F[2][1]);
        Finv[2][2] = Jinv * (-F[1][0] * F[0][1] + F[0][0] * F[1][1]);

        break;
      default:
        Assert(false, ExcInternalError());
        break;
    }
  return Finv;
}



template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::distribute(
  Vector<double>                  &residual,
  SparseMatrix<double>            &Jacobian,
  const std::vector<Type>         &local_res_typed,
  const std::vector<unsigned int> &dofs,
  const unsigned int               inner_offset,
  const double                     alpha) const
{
  const unsigned int n_local_dofs = fe_f.dofs_per_cell + fe_s.dofs_per_cell;

  if (is_sacado(local_res_typed[0]))
    {
      const std::vector<SacDouble> &local_res =
        reinterpret_cast<const std::vector<SacDouble> &>(local_res_typed);

      for (unsigned int i = 0, wi = inner_offset; i < dofs.size(); ++i, ++wi)
        {
          residual(dofs[i]) += local_res[wi].val();
          if (local_res[wi].dx() != NULL)
            if (local_res[wi].dx() != NULL)
              for (unsigned int j = 0, wj = inner_offset; j < dofs.size();
                   ++j, ++wj)
                Jacobian.add(dofs[i],
                             dofs[j],
                             (alpha * local_res[wi].fastAccessDx(wj) +
                              local_res[wi].fastAccessDx(wj + n_local_dofs)));
        }
    }
  else
    {
      const std::vector<double> *lrt =
        reinterpret_cast<const std::vector<double> *>(&local_res_typed);
      for (unsigned int i = 0, wi = inner_offset; i < dofs.size(); ++i, ++wi)
        residual(dofs[i]) += (*lrt)[wi];
    }
}

template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::distribute(
  BlockVector<double>             &residual,
  BlockSparseMatrix<double>       &Jacobian,
  const std::vector<Type>         &local_res_typed,
  const std::vector<unsigned int> &dofs_f,
  const std::vector<unsigned int> &dofs_s,
  const double                     alpha) const
{
  const unsigned int n_local_dofs = fe_f.dofs_per_cell + fe_s.dofs_per_cell;

  // Fluid - Fluid
  distribute(
    residual.block(0), Jacobian.block(0, 0), local_res_typed, dofs_f, 0, alpha);

  // Solid - Solid
  distribute(residual.block(1),
             Jacobian.block(1, 1),
             local_res_typed,
             dofs_s,
             fe_f.dofs_per_cell,
             alpha);

  if (is_sacado(local_res_typed[0]))
    {
      const std::vector<SacDouble> &local_res =
        reinterpret_cast<const std::vector<SacDouble> &>(local_res_typed);

      for (unsigned int i = 0; i < fe_f.dofs_per_cell; ++i)
        for (unsigned int j = 0, wj = fe_f.dofs_per_cell;
             j < fe_s.dofs_per_cell;
             ++j, ++wj)
          {
            if (local_res[i].dx() != NULL)
              Jacobian.block(0, 1).add(dofs_f[i],
                                       dofs_s[j],
                                       alpha * local_res[i].fastAccessDx(wj) +
                                         local_res[i].fastAccessDx(
                                           wj + n_local_dofs));

            if (local_res[wj].dx() != NULL)
              Jacobian.block(1, 0).add(dofs_s[j],
                                       dofs_f[i],
                                       alpha * local_res[wj].fastAccessDx(i) +
                                         local_res[wj].fastAccessDx(
                                           i + n_local_dofs));
          }
    }
}


template <int dim, int immersed_dim>
void
ImmersedFEM<dim, immersed_dim>::distribute_extra(
  BlockSparseMatrix<double>       &Jacobian,
  const std::vector<SacDouble>    &local_res_extra,
  const std::vector<unsigned int> &dofs_s,
  const double) const
{
  const unsigned int n_local_dofs = fe_f.dofs_per_cell + fe_s.dofs_per_cell;
  for (unsigned int i = 0, wi = fe_f.dofs_per_cell; i < fe_s.dofs_per_cell;
       ++i, wi++)
    for (unsigned int j = 0, wj = fe_f.dofs_per_cell; j < fe_s.dofs_per_cell;
         ++j, ++wj)
      {
        if (local_res_extra[wi].dx() != NULL)
          Jacobian.block(1, 1).add(dofs_s[i],
                                   dofs_s[j],
                                   local_res_extra[wi].fastAccessDx(
                                     wj + n_local_dofs));
      }
}


template <int dim, int immersed_dim>
Vector<double> &
ImmersedFEM<dim, immersed_dim>::differential_components()
{
  static Vector<double> v;
  if (v.size() == 0)
    {
      v.reinit(n_dofs(), true);
      v = 1;
      for (unsigned int i = 0; i < n_dofs_p; ++i)
        v(i + n_dofs_u) = 0;
    }
  return v;
}


template <int dim, int immersed_dim>
int
ImmersedFEM<dim, immersed_dim>::jacobian_prec(double,
                                              Vector<double> &dst,
                                              const Vector<double> &,
                                              const Vector<double> &,
                                              const Vector<double> &src,
                                              const double)
{
  JF_inv.vmult(dst, src);
  return 0;
}


template <int dim, int immersed_dim>
template <class Type>
void
ImmersedFEM<dim, immersed_dim>::apply_constraints(
  std::vector<Type>               &local_res,
  const std::vector<Type>         &local_x,
  const std::vector<unsigned int> &dofs)
{
  for (unsigned int i = 0; i < dofs.size(); ++i)
    {
      std::map<unsigned int, double>::iterator it =
        par.boundary_values.find(dofs[i]);
      if (it != par.boundary_values.end())
        {
          local_res[i] =
            scaling * ((local_x[i] - par.boundary_values_t[dofs[i]]) +
                       (local_x[local_res.size() + i] - it->second));
        }
    }
}



template <int dim, int immersed_dim>
int
ImmersedFEM<dim, immersed_dim>::jacobian(double,
                                         Vector<double> &dst,
                                         const Vector<double> &,
                                         const Vector<double> &,
                                         const Vector<double> &src,
                                         const double)
{
  xi = src;
  JF.vmult(current_xi, xi);
  dst = current_xi;
  return 0;
}



// @sect3{ The main function }

// The main function looks very much like in
// all the other tutorial programs, so there
// is little to comment on here:
int
main(int argc, char **argv)
{
  try
    {
      const std::string parameter_file =
        (argc > 1 ? argv[1] : "immersed_fem.prm");
      ProblemParameters<2, 2> par(parameter_file);
      ImmersedFEM<2>          test(par);

      test.run();
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Exception on processing: " << std::endl
                << exc.what() << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Unknown exception!" << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }
  std::cout << "----------------------------------------------------"
            << std::endl
            << "Apparently everything went fine!" << std::endl
            << "Don't forget to brush your teeth :-)" << std::endl
            << std::endl;
  return 0;
}
