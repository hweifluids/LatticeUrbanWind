#pragma once

#include "defines.hpp"
#include "opencl.hpp"
#include "units.hpp"
#include "info.hpp"
#include "luw/lattice_config.hpp"

#include <atomic>
#include <memory>
#include <vector>

uint bytes_per_cell_host();
uint bytes_per_cell_device();
uint bandwidth_bytes_per_cell_device();
uint3 resolution(const float3 box_aspect_ratio, const uint memory);

extern float3 vtk_origin_shift;

string default_filename(const string& path, const string& name, const string& extension, const ulong t);
string default_filename(const string& name, const string& extension, const ulong t);

#pragma warning(disable:26812)
enum enum_transfer_field { fi, rho_u_flags, flags, F, gi, T, fi_gi, enum_transfer_field_length };

class LBM_Domain {
private:
	uint Nx=1u, Ny=1u, Nz=1u;
	uint Dx=1u, Dy=1u, Dz=1u;
	int Ox=0, Oy=0, Oz=0;
	uint GNx=1u, GNy=1u, GNz=1u;
	std::atomic<ulong> t{0ull};

	float nu = 1.0f/6.0f;
	float fx=0.0f, fy=0.0f, fz=0.0f;
	float omega_x=0.0f, omega_y=0.0f, omega_z=0.0f;
	float gx=0.0f, gy=0.0f, gz=0.0f;
	float sigma=0.0f;
	float alpha=0.0f, beta=0.0f, T_avg=1.0f;
	int temperature_outlet_face = 0;
	bool step_writes_macros_ = true;
	bool last_step_wrote_macros_ = true;
	bool free_slip_boundaries_ = false;
	luw::FeatureSet features_;

	Device device;
	Kernel kernel_initialize;
	Kernel kernel_stream_collide;
	Kernel kernel_update_fields;
	Kernel kernel_temperature_outlet;
	Kernel kernel_free_slip;
	uint init_force_flag_slot_ = 0u;
	uint stream_force_flag_slot_ = 0u;
	uint stream_write_flag_slot_ = 0u;
	uint update_force_flag_slot_ = 0u;
	uint update_write_slot_ = 0u;
	uint update_sample_slot_ = 0u;
	uint update_ibm_support_slot_ = 0u;

	Memory<uchar> fi;
	Memory<uchar> gi;
	Memory<float> buffer_rate_;
	Memory<float> sponge_rate_;
	Memory<float> sgs_bucket_sum_;
	Memory<float> sgs_bucket_max_;
	Memory<uint> sgs_bucket_count_;
	ulong t_last_update_fields = max_ulong;

	struct DeviceStatistics {
		Memory<float> mean_u, mean_rho, m2_u, mean_T;
		Kernel accumulate;
		uint inv_slot = 0u;
		bool active = false;
		bool temperature = false;
	} statistics_;

	struct ProbeSampler {
		Memory<ulong> cells;
		Memory<float> velocity;
		vector<ulong> slots;
		Kernel gather;
	} probes_;

	void allocate(Device& device);
	string device_defines() const;

public:
	Memory<float> rho;
	Memory<float> u;
	Memory<uchar> flags;
	Memory<float> F;
	Memory<float> T;
	Memory<float> F_ibm;
	Memory<uchar> surface_ibm_active;
	Memory<ushort> wall_model_surface;

	Memory<char> transfer_buffer_p, transfer_buffer_m;
	Kernel kernel_transfer[enum_transfer_field::enum_transfer_field_length][2];
	void allocate_transfer(Device& device);
	ulong get_area(const uint direction) const;
	void enqueue_transfer_extract_field(Kernel& kernel_transfer_extract_field, const uint direction, const uint bytes_per_cell);
	void enqueue_transfer_insert_field(Kernel& kernel_transfer_insert_field, const uint direction, const uint bytes_per_cell);

	LBM_Domain(const Device_Info& device_info, const uint Nx, const uint Ny, const uint Nz,
	           const uint Dx, const uint Dy, const uint Dz, const int Ox, const int Oy, const int Oz,
	           const float nu, const float fx, const float fy, const float fz,
	           const float sigma, const float alpha, const float beta,
	           const luw::FeatureSet& features, const bool verbose=true, const bool free_slip_boundaries=false);

	void enqueue_initialize();
	void enqueue_stream_collide();
	void enqueue_update_fields();
	void enqueue_temperature_outlet();
	void enqueue_free_slip(uint face_mask);
	void enqueue_ibm_base_predictor(const Memory<ulong>& support_cells, ulong count);
	void start_subgrid_sample();
	Subgrid_Statistics finish_subgrid_sample();

	bool enable_statistics(bool include_temperature, uint later_mib);
	void disable_statistics();
	void reset_statistics();
	void sample_statistics(float inverse_samples);
	bool statistics_active() const { return statistics_.active; }
	bool statistics_has_temperature() const { return statistics_.temperature; }
	Memory<float>& statistics_mean_u() { return statistics_.mean_u; }
	Memory<float>& statistics_mean_rho() { return statistics_.mean_rho; }
	Memory<float>& statistics_m2_u() { return statistics_.m2_u; }
	Memory<float>& statistics_mean_T() { return statistics_.mean_T; }

	bool configure_probes(const vector<ulong>& local_cells, const vector<ulong>& slots, uint later_mib);
	void disable_probes();
	bool has_probes() const { return !probes_.slots.empty(); }
	void sample_probes();
	Memory<float>& probe_velocity() { return probes_.velocity; }
	const vector<ulong>& probe_slots() const { return probes_.slots; }

	void increment_time_step(const uint steps=1u);
	void reset_time_step();
	void finish_queue();

	const Device& get_device() const { return device; }
	Device& get_device_mutable() { return device; }
	const luw::FeatureSet& get_features() const { return features_; }
	Memory<uchar>& get_fi() { return fi; }
	const Memory<uchar>& get_fi() const { return fi; }
	Memory<uchar>& get_gi() { return gi; }
	const Memory<uchar>& get_gi() const { return gi; }

	uint get_Nx() const { return Nx; }
	uint get_Ny() const { return Ny; }
	uint get_Nz() const { return Nz; }
	ulong get_N() const { return (ulong)Nx*(ulong)Ny*(ulong)Nz; }
	uint get_Dx() const { return Dx; }
	uint get_Dy() const { return Dy; }
	uint get_Dz() const { return Dz; }
	uint get_D() const { return Dx*Dy*Dz; }
	int get_Ox() const { return Ox; }
	int get_Oy() const { return Oy; }
	int get_Oz() const { return Oz; }
	uint get_GNx() const { return GNx; }
	uint get_GNy() const { return GNy; }
	uint get_GNz() const { return GNz; }
	float get_nu() const { return nu; }
	float get_tau() const { return 3.0f*get_nu()+0.5f; }
	float get_fx() const { return fx; }
	float get_fy() const { return fy; }
	float get_fz() const { return fz; }
	float get_omega_x() const { return omega_x; }
	float get_omega_y() const { return omega_y; }
	float get_omega_z() const { return omega_z; }
	float get_gx() const { return gx; }
	float get_gy() const { return gy; }
	float get_gz() const { return gz; }
	int get_temperature_outlet_face() const { return temperature_outlet_face; }
	float get_sigma() const { return sigma; }
	float get_alpha() const { return alpha; }
	float get_beta() const { return beta; }
	ulong get_t() const { return t.load(std::memory_order_acquire); }
	uint get_velocity_set() const { return features_.velocity_set; }
	uint get_ddf_bytes() const { return features_.ddf_bytes; }
	bool has_temperature() const { return features_.temperature_enabled; }
	bool has_ibm_storage() const { return features_.surface_ibm.enabled; }
	const Wall_Model_Lattice& wall_model() const { return features_.wall_model; }

	void set_fx(const float v) { fx = v; }
	void set_fy(const float v) { fy = v; }
	void set_fz(const float v) { fz = v; }
	void set_f(const float x, const float y, const float z) { fx = x; fy = y; fz = z; }
	void set_rotation(const float ox, const float oy, const float oz) { omega_x = ox; omega_y = oy; omega_z = oz; }
	void set_gravity(const float x, const float y, const float z) { gx = x; gy = y; gz = z; }
	void set_temperature_outlet_face(const int face) { temperature_outlet_face = face; }
	void set_step_writes_macros(const bool write) { step_writes_macros_ = write; }
	void ensure_force_host();

	void voxelize_mesh_on_device(const Mesh* mesh, const uchar flag=TYPE_S,
	                             const float3& rotation_center=float3(0.0f),
	                             const float3& linear_velocity=float3(0.0f),
	                             const float3& rotational_velocity=float3(0.0f),
	                             int forced_axis=-1,
	                             const vector<uint>* subset=nullptr);
	void enqueue_unvoxelize_mesh_on_device(const Mesh* mesh, const uchar flag=TYPE_S);
	void enqueue_finalize_voxelize_and(const Mesh* mesh);
};

class LBM {
private:
	uint Nx=1u, Ny=1u, Nz=1u;
	uint Dx=1u, Dy=1u, Dz=1u;
	bool initialized_ = false;
	bool ever_initialized_ = false;
	luw::FeatureSet features_;
	luw::SelectionLock selection_lock_;
	std::unique_ptr<luw::ImmersedForcing> immersed_forcing_;
	int temperature_outlet_face_ = 0;

	void construct(const vector<Device_Info>& device_infos, uint Nx, uint Ny, uint Nz,
	               uint Dx, uint Dy, uint Dz, float nu, float fx, float fy, float fz,
	               float sigma, float alpha, float beta, bool verbose, bool free_slip_boundaries);
	void sanity_checks_constructor(const vector<Device_Info>& device_infos, uint Nx, uint Ny, uint Nz,
	                               uint Dx, uint Dy, uint Dz, float nu, float fx, float fy, float fz,
	                               float sigma, float alpha, float beta);
	void sanity_checks_initialization();
	void build_wall_columns();
	void do_time_step();

	void communicate_field(const enum_transfer_field field, const uint bytes_per_cell);
	void communicate_fi();
	void communicate_gi();
	void communicate_fi_gi();
	void communicate_rho_u_flags();
	void communicate_flags();
	void communicate_F();
	void communicate_T();

public:
	template<typename T> class Memory_Container {
	private:
		ulong N = 0ull;
		uint d = 1u;
		LBM* lbm = nullptr;
		Memory<T>** buffers = nullptr;
		string name = "";

		uint Nx=1u, Ny=1u, Nz=1u, Dx=1u, Dy=1u, Dz=1u, D=1u;
		uint NxDx=1u, NyDy=1u, NzDz=1u, Hx=0u, Hy=0u, Hz=0u;
		ulong NxNy=1ull, local_Nx=1ull, local_Ny=1ull, local_Nz=1ull, local_N=1ull;
		inline void initialize_auxiliary_variables() {
			Nx = lbm->get_Nx(); Ny = lbm->get_Ny(); Nz = lbm->get_Nz();
			Dx = lbm->get_Dx(); Dy = lbm->get_Dy(); Dz = lbm->get_Dz();
			D = Dx*Dy*Dz;
			NxNy = (ulong)Nx*(ulong)Ny;
			NxDx = Nx/Dx; NyDy = Ny/Dy; NzDz = Nz/Dz;
			Hx = Dx>1u ? 1u : 0u; Hy = Dy>1u ? 1u : 0u; Hz = Dz>1u ? 1u : 0u;
			local_Nx = (ulong)(NxDx+2u*Hx); local_Ny = (ulong)(NyDy+2u*Hy); local_Nz = (ulong)(NzDz+2u*Hz);
			local_N = local_Nx*local_Ny*local_Nz;
		}
		inline void initialize_auxiliary_pointers() {
			x = Pointer(this, 0x0u);
			if(d>0x1u) y = Pointer(this, 0x1u);
			if(d>0x2u) z = Pointer(this, 0x2u);
		}
		inline void ensure_host_for(const uint dom) const {
			if(!buffers[dom]->has_host_buffer()) buffers[dom]->add_host_buffer(false);
		}
		inline T& reference(const ulong i) {
			if(D==1u) {
				ensure_host_for(0u);
				return buffers[0]->data()[i];
			} else {
				const ulong global_i = i%N, t = global_i%NxNy;
				const uint gx=(uint)(t%(ulong)Nx), gy=(uint)(t/(ulong)Nx), gz=(uint)(global_i/NxNy);
				const uint px=gx%NxDx, py=gy%NyDy, pz=gz%NzDz, dx=gx/NxDx, dy=gy/NyDy, dz=gz/NzDz;
				const uint dom = dx+(dy+dz*Dy)*Dx;
				ensure_host_for(dom);
				const ulong local_i = (ulong)(px+Hx)+((ulong)(py+Hy)+(ulong)(pz+Hz)*local_Ny)*local_Nx;
				const ulong local_dim = i/N;
				return buffers[dom]->data()[local_i+local_dim*local_N];
			}
		}
		inline T& reference(const ulong i, const uint dimension) {
			if(D==1u) {
				ensure_host_for(0u);
				return buffers[0]->data()[i+(ulong)dimension*N];
			} else {
				const ulong global_i = i%N, t = global_i%NxNy;
				const uint gx=(uint)(t%(ulong)Nx), gy=(uint)(t/(ulong)Nx), gz=(uint)(global_i/NxNy);
				const uint px=gx%NxDx, py=gy%NyDy, pz=gz%NzDz, dx=gx/NxDx, dy=gy/NyDy, dz=gz/NzDz;
				const uint dom = dx+(dy+dz*Dy)*Dx;
				ensure_host_for(dom);
				const ulong local_i = (ulong)(px+Hx)+((ulong)(py+Hy)+(ulong)(pz+Hz)*local_Ny)*local_Nx;
				const ulong local_dim = max(i/N, (ulong)dimension);
				return buffers[dom]->data()[local_i+local_dim*local_N];
			}
		}
		inline string vtk_type() const {
			if constexpr(std::is_same<T, char>::value) return "char";
			else if constexpr(std::is_same<T, uchar>::value) return "unsigned_char";
			else if constexpr(std::is_same<T, short>::value) return "short";
			else if constexpr(std::is_same<T, ushort>::value) return "unsigned_short";
			else if constexpr(std::is_same<T, int>::value) return "int";
			else if constexpr(std::is_same<T, uint>::value) return "unsigned_int";
			else if constexpr(std::is_same<T, slong>::value) return "long";
			else if constexpr(std::is_same<T, ulong>::value) return "unsigned_long";
			else if constexpr(std::is_same<T, float>::value) return "float";
			else if constexpr(std::is_same<T, double>::value) return "double";
			else { print_error("Error in vtk_type(): Type not supported."); return ""; }
		}
		inline void write_vtk(const string& path, const bool convert_to_si_units=true, const bool print_saved_message=true, const uint Nz_write=0u) {
			float spacing = 1.0f;
			T unit_conversion_factor = (T)1;
			const bool is_T = (name == "T");
			if(convert_to_si_units) {
				spacing = units.si_x(1.0f);
				if(name=="rho") unit_conversion_factor = (T)units.si_rho(1.0f);
				if(name=="u"  ) unit_conversion_factor = (T)units.si_u(1.0f);
				if(name=="F"  ) unit_conversion_factor = (T)units.si_F(1.0f);
			}
			const uint Nz_out = (Nz_write > 0u && Nz_write < Nz) ? Nz_write : Nz;
			const ulong total_points = (ulong)Nx * (ulong)Ny * (ulong)Nz_out;
			const string filename = create_file_extension(path, ".vtk");
			float3 origin = spacing*float3(0.5f-0.5f*(float)Nx, 0.5f-0.5f*(float)Ny, 0.5f-0.5f*(float)Nz);
			if(convert_to_si_units) origin += vtk_origin_shift;
			const string header =
				"# vtk DataFile Version 3.0\nFluidX3D "+filename.substr(filename.find_last_of("/\\")+1)+"\nBINARY\nDATASET STRUCTURED_POINTS\n"
				"DIMENSIONS "+to_string(Nx)+" "+to_string(Ny)+" "+to_string(Nz_out)+"\n"
				"ORIGIN "+to_string(origin.x)+" "+to_string(origin.y)+" "+to_string(origin.z)+"\n"
				"SPACING "+to_string(spacing)+" "+to_string(spacing)+" "+to_string(spacing)+"\n"
				"POINT_DATA "+to_string(total_points)+"\n"
				"SCALARS data "+vtk_type()+" "+to_string(dimensions())+"\nLOOKUP_TABLE default\n";
			const uint chunk_size_MB = max(4u, 4u*thread::hardware_concurrency());
			const ulong chunk_elements = max(1ull, (1048576ull*(ulong)chunk_size_MB)/((ulong)dimensions()*sizeof(T)));
			const ulong chunks = total_points/chunk_elements, chunk_remainder = total_points%chunk_elements;
			T* data = new T[chunk_elements*(ulong)dimensions()];
			create_folder(filename);
			std::ofstream file(filename, std::ios::out|std::ios::binary);
			file.write(header.c_str(), header.length());
			for(ulong c=0ull; c<chunks+1ull; c++) {
				const ulong count = c<chunks ? chunk_elements : chunk_remainder;
				if(count==0ull) break;
				parallel_for(count, [&](ulong i) {
					for(uint dim=0u; dim<dimensions(); dim++) {
						T val = reference(c*chunk_elements+i, dim);
						if(convert_to_si_units) {
							if constexpr(std::is_same<T, float>::value) {
								val = is_T ? units.si_T(val) : (unit_conversion_factor * val);
							} else {
								val = (T)(unit_conversion_factor * val);
							}
						}
						data[i*(ulong)dimensions()+(ulong)dim] = reverse_bytes(val);
					}
				});
				file.write((char*)data, count*(ulong)dimensions()*sizeof(T));
			}
			file.close();
			delete[] data;
			if(print_saved_message) {
				info.allow_printing.lock();
				print_info("File \""+filename+"\" saved.");
				info.allow_printing.unlock();
			}
		}

	public:
		class Pointer {
		private:
			Memory_Container* memory = nullptr;
			uint dimension = 0u;
		public:
			inline Pointer() {}
			inline Pointer(Memory_Container* memory, const uint dimension) : memory(memory), dimension(dimension) {}
			inline T& operator[](const ulong i) { return memory->reference(i, dimension); }
			inline const T& operator[](const ulong i) const { return const_cast<Memory_Container*>(memory)->reference(i, dimension); }
		};
		Pointer x, y, z;

		inline Memory_Container(LBM* lbm, Memory<T>** buffers, const string& name) {
			this->N = lbm->get_N();
			this->d = buffers[0]->dimensions();
			if(this->N*(ulong)this->d==0ull) print_error("Memory size must be larger than 0.");
			this->lbm = lbm;
			this->buffers = buffers;
			this->name = name;
			initialize_auxiliary_variables();
			initialize_auxiliary_pointers();
		}
		inline Memory_Container() {}
		inline ~Memory_Container() { delete[] buffers; buffers = nullptr; }
		inline Memory_Container& operator=(Memory_Container&& memory) noexcept {
			delete[] buffers;
			this->N = memory.N;
			this->d = memory.d;
			this->lbm = memory.lbm;
			this->buffers = memory.buffers;
			memory.buffers = nullptr;
			this->name = memory.name;
			if(this->lbm) {
				initialize_auxiliary_variables();
				initialize_auxiliary_pointers();
			}
			return *this;
		}
		inline void reset(const T value=(T)0) {
			for(uint dom=0u; dom<D; dom++) {
				if(buffers[dom]->has_host_buffer()) buffers[dom]->reset(value);
				else buffers[dom]->enqueue_zero_device();
			}
		}
		inline bool valid() const { return buffers != nullptr && N > 0ull; }
		inline const ulong length() const { return N; }
		inline const uint dimensions() const { return d; }
		inline const ulong range() const { return N*(ulong)d; }
		inline const ulong capacity() const { return N*(ulong)d*sizeof(T); }
		inline T& operator[](const ulong i) { return reference(i); }
		inline const T& operator[](const ulong i) const { return const_cast<Memory_Container*>(this)->reference(i); }
		inline const T operator()(const ulong i) const { return const_cast<Memory_Container*>(this)->reference(i); }
		inline const T operator()(const ulong i, const uint dimension) const { return const_cast<Memory_Container*>(this)->reference(i, dimension); }
		inline void read_from_device() {
			if(lbm->initialized()) {
				for(uint dom=0u; dom<D; dom++) lbm->lbm_domain[dom]->enqueue_update_fields();
			}
			for(uint dom=0u; dom<D; dom++) {
				ensure_host_for(dom);
				buffers[dom]->enqueue_read_from_device();
			}
			for(uint dom=0u; dom<D; dom++) buffers[dom]->finish_queue();
		}
		inline void write_to_device() {
			for(uint dom=0u; dom<D; dom++) {
				if(buffers[dom]->has_host_buffer()) buffers[dom]->enqueue_write_to_device();
			}
			for(uint dom=0u; dom<D; dom++) buffers[dom]->finish_queue();
		}
		inline void copy_contiguous_component(const uint comp, T* dst, const uint z_begin, const uint z_end) const {
			if(z_end <= z_begin) return;
			const ulong slice_cells = (ulong)Nx * (ulong)Ny;
			if(D == 1u) {
				ensure_host_for(0u);
				const T* src = buffers[0]->data() + (ulong)comp * N + (ulong)z_begin * slice_cells;
				std::copy(src, src + (ulong)(z_end - z_begin) * slice_cells, dst);
				return;
			}
			for(uint dom=0u; dom<D; ++dom) ensure_host_for(dom);
			parallel_for((ulong)(z_end - z_begin), [&](const ulong dz_idx) {
				const uint gz = z_begin + (uint)dz_idx;
				const uint dom_z = gz / NzDz;
				const uint lz = (gz % NzDz) + Hz;
				for(uint gy=0u; gy<Ny; ++gy) {
					const uint dom_y = gy / NyDy;
					const uint ly = (gy % NyDy) + Hy;
					T* out_row = dst + (dz_idx * (ulong)Ny + (ulong)gy) * (ulong)Nx;
					for(uint dom_x=0u; dom_x<Dx; ++dom_x) {
						const uint dom = dom_x + (dom_y + dom_z * Dy) * Dx;
						const T* src = buffers[dom]->data() + (ulong)comp * local_N
							+ (ulong)Hx + ((ulong)ly + (ulong)lz * local_Ny) * local_Nx;
						std::copy(src, src + NxDx, out_row + (ulong)dom_x * NxDx);
					}
				}
			});
		}
		inline void write_host_to_vtk(const string& path="", const bool convert_to_si_units=true, const bool print_saved_message=true, const uint Nz_write=0u) {
			write_vtk(default_filename(path, name, ".vtk", lbm->get_t()), convert_to_si_units, print_saved_message, Nz_write);
		}
		inline void write_device_to_vtk(const string& path="", const bool convert_to_si_units=true, const bool print_saved_message=true, const uint Nz_write=0u) {
			read_from_device();
			write_host_to_vtk(path, convert_to_si_units, print_saved_message, Nz_write);
		}
	};

	LBM_Domain** lbm_domain = nullptr;

	Memory_Container<float> rho;
	Memory_Container<float> u;
	Memory_Container<uchar> flags;
	Memory_Container<float> F;
	Memory_Container<float> T;

	LBM(const vector<Device_Info>& device_infos, uint Nx, uint Ny, uint Nz,
	    uint Dx, uint Dy, uint Dz, float nu, float fx=0.0f, float fy=0.0f, float fz=0.0f,
	    float sigma=0.0f, float alpha=0.0f, float beta=0.0f, bool verbose=true, bool free_slip_boundaries=false);
	LBM(uint Nx, uint Ny, uint Nz, uint Dx, uint Dy, uint Dz, float nu,
	    float fx=0.0f, float fy=0.0f, float fz=0.0f, float sigma=0.0f, float alpha=0.0f, float beta=0.0f,
	    uint particles_N=0u, float particles_rho=0.0f);
	LBM(uint Nx, uint Ny, uint Nz, float nu,
	    float fx=0.0f, float fy=0.0f, float fz=0.0f, float sigma=0.0f, float alpha=0.0f, float beta=0.0f,
	    uint particles_N=0u, float particles_rho=1.0f);
	LBM(uint3 N, uint Dx, uint Dy, uint Dz, float nu,
	    float fx=0.0f, float fy=0.0f, float fz=0.0f, float sigma=0.0f, float alpha=0.0f, float beta=0.0f,
	    uint particles_N=0u, float particles_rho=0.0f);
	LBM(uint3 N, float nu,
	    float fx=0.0f, float fy=0.0f, float fz=0.0f, float sigma=0.0f, float alpha=0.0f, float beta=0.0f,
	    uint particles_N=0u, float particles_rho=1.0f);
	~LBM();

	void initialize();
	void initialize_once() { if(!initialized_) initialize(); }
	bool initialized() const { return initialized_; }
	bool ever_initialized() const { return ever_initialized_; }
	void reset();
	void step();
	void advance() { initialize_once(); step(); }
	void run(const ulong steps=max_ulong, const ulong total_steps=max_ulong);
	void update_fields();
	void refresh_macros() { update_fields(); }
	void synchronize();
	void publish_flags();
	void free_slip(uint face_mask);
	void prepare_advection();
	Subgrid_Statistics subgrid_statistics();

	void attach_immersed_forcing(std::unique_ptr<luw::ImmersedForcing> forcing);
	void detach_immersed_forcing();
	bool has_immersed_forcing() const { return immersed_forcing_ != nullptr; }
	luw::ImmersedForcing* immersed_forcing() const { return immersed_forcing_.get(); }

	bool enable_statistics(bool include_temperature, uint later_mib);
	void disable_statistics();
	void reset_statistics();
	void sample_statistics(ulong samples);
	bool statistics_active() const;
	void read_statistics(vector<float>& mean_u, vector<float>& mean_rho, vector<float>& mean_T,
	                     vector<float>& m2_u, vector<float>& m2_v, vector<float>& m2_w);

	bool configure_probes(const vector<ulong>& global_cells, uint later_mib);
	void disable_probes();
	bool probes_active() const;
	void sample_probes(vector<float>& samples);

	uint get_Nx() const { return Nx; }
	uint get_Ny() const { return Ny; }
	uint get_Nz() const { return Nz; }
	ulong get_N() const { return (ulong)Nx*(ulong)Ny*(ulong)Nz; }
	uint get_Dx() const { return Dx; }
	uint get_Dy() const { return Dy; }
	uint get_Dz() const { return Dz; }
	uint get_D() const { return Dx*Dy*Dz; }
	float get_nu() const { return lbm_domain[0]->get_nu(); }
	float get_tau() const { return 3.0f*get_nu()+0.5f; }
	float get_Re_max() const { return 0.57735027f*sqrt((float)(sq(Nx)+sq(Ny)+sq(Nz)))/get_nu(); }
	float get_fx() const { return lbm_domain[0]->get_fx(); }
	float get_fy() const { return lbm_domain[0]->get_fy(); }
	float get_fz() const { return lbm_domain[0]->get_fz(); }
	float get_omega_x() const { return lbm_domain[0]->get_omega_x(); }
	float get_omega_y() const { return lbm_domain[0]->get_omega_y(); }
	float get_omega_z() const { return lbm_domain[0]->get_omega_z(); }
	float get_gx() const { return lbm_domain[0]->get_gx(); }
	float get_gy() const { return lbm_domain[0]->get_gy(); }
	float get_gz() const { return lbm_domain[0]->get_gz(); }
	int get_temperature_outlet_face() const { return temperature_outlet_face_; }
	float get_sigma() const { return lbm_domain[0]->get_sigma(); }
	float get_alpha() const { return lbm_domain[0]->get_alpha(); }
	float get_beta() const { return lbm_domain[0]->get_beta(); }
	ulong get_t() const { return lbm_domain[0]->get_t(); }
	uint get_velocity_set() const { return features_.velocity_set; }
	uint get_ddf_bytes() const { return features_.ddf_bytes; }
	const char* get_ddf_storage_name() const {
		return features_.storage == DDF_Storage::FP16S ? "FP16S" : features_.storage == DDF_Storage::FP16C ? "FP16C" : "FP32";
	}
	bool has_temperature() const { return features_.temperature_enabled; }
	const char* get_temperature_lattice_name() const {
		return features_.temperature == Temperature_Lattice::Q19 ? "D3Q19" : "D3Q7";
	}
	bool has_ibm_storage() const { return features_.surface_ibm.enabled; }
	const luw::FeatureSet& features() const { return features_; }

	void set_fx(const float fx) { for(uint d=0u; d<get_D(); d++) lbm_domain[d]->set_fx(fx); }
	void set_fy(const float fy) { for(uint d=0u; d<get_D(); d++) lbm_domain[d]->set_fy(fy); }
	void set_fz(const float fz) { for(uint d=0u; d<get_D(); d++) lbm_domain[d]->set_fz(fz); }
	void set_f(const float fx, const float fy, const float fz) { set_fx(fx); set_fy(fy); set_fz(fz); }
	void set_rotation(const float ox, const float oy, const float oz) { for(uint d=0u; d<get_D(); d++) lbm_domain[d]->set_rotation(ox, oy, oz); }
	void set_gravity(const float x, const float y, const float z) { for(uint d=0u; d<get_D(); d++) lbm_domain[d]->set_gravity(x, y, z); }
	bool set_temperature_outlet_face(int face);
	bool set_temperature_outlet_face(const Temperature_Outlet_Face face) { return set_temperature_outlet_face((int)face); }
	void set_step_writes_macros(const bool write) { for(uint d=0u; d<get_D(); d++) lbm_domain[d]->set_step_writes_macros(write); }

	void coordinates(const ulong n, uint& x, uint& y, uint& z) const {
		const ulong t = n%((ulong)Nx*(ulong)Ny);
		x = (uint)(t%(ulong)Nx);
		y = (uint)(t/(ulong)Nx);
		z = (uint)(n/((ulong)Nx*(ulong)Ny));
	}
	void coordinates(const float3& p, uint& x, uint& y, uint& z) const {
		const int ix = (int)std::lround((double)p.x + 0.5 * (double)Nx - 0.5);
		const int iy = (int)std::lround((double)p.y + 0.5 * (double)Ny - 0.5);
		const int iz = (int)std::lround((double)p.z + 0.5 * (double)Nz - 0.5);
		x = (uint)clamp(ix, 0, (int)Nx - 1);
		y = (uint)clamp(iy, 0, (int)Ny - 1);
		z = (uint)clamp(iz, 0, (int)Nz - 1);
	}
	ulong index(const uint x, const uint y, const uint z) const {
		return (ulong)x+((ulong)y+(ulong)z*(ulong)Ny)*(ulong)Nx;
	}
	ulong index(const uint3 xyz) const { return index(xyz.x, xyz.y, xyz.z); }
	float3 position(const uint x, const uint y, const uint z) const {
		return float3((float)x-0.5f*(float)Nx+0.5f, (float)y-0.5f*(float)Ny+0.5f, (float)z-0.5f*(float)Nz+0.5f);
	}
	float3 size() const { return float3((float)Nx, (float)Ny, (float)Nz); }
	float3 center() const { return float3(0.5f*(float)Nx-0.5f, 0.5f*(float)Ny-0.5f, 0.5f*(float)Nz-0.5f); }
	uint smallest_side_length() const { return min(min(Nx, Ny), Nz); }
	uint largest_side_length() const { return max(max(Nx, Ny), Nz); }
	void write_status(const string& path="");

	void voxelize_mesh_on_device(const Mesh* mesh, const uchar flag=TYPE_S,
	                             const float3& rotation_center=float3(0.0f),
	                             const float3& linear_velocity=float3(0.0f),
	                             const float3& rotational_velocity=float3(0.0f));
	void unvoxelize_mesh_on_device(const Mesh* mesh, const uchar flag=TYPE_S);
	void finalize_voxelize_and(const Mesh* mesh);
	void write_mesh_to_vtk(const Mesh* mesh, const string& path="", const bool convert_to_si_units=true) const;
	void voxelize_stl(const string& path, const float3& center, const float3x3& rotation, const float size=0.0f, const uchar flag=TYPE_S);
	void voxelize_stl(const string& path, const float3x3& rotation, const float size=0.0f, const uchar flag=TYPE_S);
	void voxelize_stl(const string& path, const float3& center, const float size=0.0f, const uchar flag=TYPE_S);
	void voxelize_stl(const string& path, const float size=0.0f, const uchar flag=TYPE_S);
};

vector<Device_Info> smart_device_selection(const uint D, const bool use_shared_contexts=true);
