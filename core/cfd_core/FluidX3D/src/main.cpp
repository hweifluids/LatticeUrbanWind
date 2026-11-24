#include "info.hpp"
#include "lbm.hpp"
#include "setup.hpp"
#include <atomic>

std::atomic<int> fluidx3d_exit_code{0};
vector<string> main_arguments;
std::atomic_bool running{true};

void main_physics() {
	info.print_logo();
	try {
		main_setup(); // execute setup
	} catch(const std::exception& e) {
		print_message(string("Unhandled exception: ") + e.what(), "Error", color_red);
		fluidx3d_exit_code.store(1);
	} catch(...) {
		print_message("Unhandled unknown exception.", "Error", color_red);
		fluidx3d_exit_code.store(1);
	}
	running = false;
}

int main(int argc, char* argv[]) {
	info.allow_printing.lock();
	main_arguments = get_main_arguments(argc, argv);
	thread compute_thread(main_physics);
	info.allow_printing.unlock();
	do { // main console loop
		info.print_update();
		sleep(0.050);
	} while(running);
	compute_thread.join();
	return fluidx3d_exit_code.load();
}