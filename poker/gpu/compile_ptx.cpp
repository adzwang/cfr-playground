// Compile the solver's CUDA sources to an embedded PTX string during the Bazel build.

#include "compiler.hpp"

#include <iostream>
#include <iterator>

int main() try {
    const std::string source(std::istreambuf_iterator<char>(std::cin), {});
    const auto ptx = gpu::compile_ptx(source, gpu::portable_target());

    std::cout << "R\"ptx(" << ptx.data() << ")ptx\"\n";
    return std::cout ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
