add_executable(nnetwork neuralnetwork.cpp )
target_link_libraries(nnetwork PRIVATE eigen)
target_compile_features(nnetwork PRIVATE cxx_std_20)