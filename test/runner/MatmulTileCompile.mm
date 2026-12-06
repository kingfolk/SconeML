#include "src/tensor/MatmulGPU.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <iostream>
using namespace sconeml::tensor;
int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    @autoreleasepool {
      auto device = MTLCreateSystemDefaultDevice();
      if (!device) {
        if (required)
          throw std::runtime_error("real Metal required for tiled compile");
        std::cout << "SKIP tiled source compile: no Metal GPU\n";
        return 0;
      }
      auto p = exportMatmulMetal(makeMatmulPlan(std::array<int64_t, 2>{17, 19},
                                                std::array<int64_t, 2>{19, 23}),
                                 MatmulKernel::Tiled16);
      auto options = [MTLCompileOptions new];
      if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions =
            MTLMathFloatingPointFunctionsPrecise;
      } else {
        options.fastMathEnabled = NO;
      }
      NSError *error = nil;
      auto library = [device
          newLibraryWithSource:[NSString stringWithUTF8String:p.source.c_str()]
                       options:options
                         error:&error];
      if (!library)
        throw std::runtime_error(error ? [error.localizedDescription UTF8String]
                                       : "shader compilation failed");
      auto function = [library newFunctionWithName:@"matmul_tiled16"];
      if (!function)
        throw std::runtime_error("missing tiled entrypoint");
      auto pipeline = [device newComputePipelineStateWithFunction:function
                                                            error:&error];
      if (!pipeline)
        throw std::runtime_error(error ? [error.localizedDescription UTF8String]
                                       : "pipeline creation failed");
      planMatmulTiled(p.plan, {},
                      {pipeline.maxTotalThreadsPerThreadgroup,
                       device.maxThreadsPerThreadgroup.width,
                       device.maxThreadsPerThreadgroup.height,
                       device.maxThreadgroupMemoryLength,
                       device.maxBufferLength});
      if (pipeline.staticThreadgroupMemoryLength < 2048 ||
          pipeline.staticThreadgroupMemoryLength >
              device.maxThreadgroupMemoryLength)
        throw std::runtime_error("unexpected compiled threadgroup memory");
      std::cout << "Tiled shader compiled on " << [device.name UTF8String]
                << "; static shared bytes="
                << pipeline.staticThreadgroupMemoryLength
                << " (no dispatch in M10-A)\n";
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
