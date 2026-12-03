cmake_minimum_required(VERSION 3.16)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
# Only build the components reachable from main
idf_build_set_property(MINIMAL_BUILD ON)
project(fall_detector)
