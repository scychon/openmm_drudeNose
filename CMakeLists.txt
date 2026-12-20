#---------------------------------------------------
# OpenMM Drude Nose-Hoover Plugin
#
# Creates OpenMMDrudeTGNH plugin library.
#
# Windows:
#   OpenMMDrudeTGNH.dll
#   OpenMMDrudeTGNH.lib
# Unix:
#   libOpenMMDrudeTGNH.so
#----------------------------------------------------

CMAKE_MINIMUM_REQUIRED(VERSION 3.19)
PROJECT(DrudeTGNH LANGUAGES CXX)
SET(CMAKE_CXX_STANDARD 17)
SET(CMAKE_CXX_STANDARD_REQUIRED ON)

# We need to know where OpenMM is installed so we can access the headers and libraries.
SET(OPENMM_DIR "/usr/local/openmm" CACHE PATH "Where OpenMM is installed")
SET(OPENMM_INCLUDE_DIR "${OPENMM_DIR}/include/openmm/reference")
INCLUDE_DIRECTORIES("${OPENMM_DIR}/include")
#INCLUDE_DIRECTORIES("${OPENMM_DIR}/include" "${OPENMM_DIR}/include/openmm" "${OPENMM_DIR}/include/openmm/reference")
LINK_DIRECTORIES("${OPENMM_DIR}/lib" "${OPENMM_DIR}/lib/plugins")
# Resolve the matching OpenMM libraries when using a non-system prefix.
SET(CMAKE_INSTALL_RPATH "${OPENMM_DIR}/lib;${OPENMM_DIR}/lib/plugins;${CMAKE_INSTALL_PREFIX}/lib")

#FOREACH(subdir ${OPENMM_INCLUDE_DIR})
#    INCLUDE_DIRECTORIES(BEFORE ${OPENMM_INCLUDE_DIR}/${subdir})
#ENDFOREACH(subdir)

# set flags for linking on mac
IF(APPLE)
    SET (CMAKE_INSTALL_NAME_DIR "@rpath")
    SET(EXTRA_COMPILE_FLAGS "-msse2 -stdlib=libc++")
ENDIF(APPLE)

# Select where to install
IF(${CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT})
    IF(WIN32)
        SET(CMAKE_INSTALL_PREFIX "$ENV{ProgramFiles}/OpenMM" CACHE PATH "Where to install the plugin" FORCE)
    ELSE(WIN32)
        SET(CMAKE_INSTALL_PREFIX "/usr/local/openmm" CACHE PATH "Where to install the plugin" FORCE)
    ENDIF(WIN32)
ENDIF(${CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT})

# The source is organized into subdirectories, but we handle them all from
# this CMakeLists file rather than letting CMake visit them as SUBDIRS.
SET(DRUDETGNH_PLUGIN_SOURCE_SUBDIRS openmmapi serialization)

# Set the library name
SET(DRUDETGNH_LIBRARY_NAME OpenMMDrudeTGNH)
SET(SHARED_DRUDETGNH_TARGET ${DRUDETGNH_LIBRARY_NAME})

# These are all the places to search for header files which are to be part of the API.
SET(API_INCLUDE_DIRS "openmmapi/include" "openmmapi/include/openmm")

# Locate header files.
SET(API_INCLUDE_FILES)
FOREACH(dir ${API_INCLUDE_DIRS})
    FILE(GLOB fullpaths ${dir}/*.h)
    SET(API_INCLUDE_FILES ${API_INCLUDE_FILES} ${fullpaths})
ENDFOREACH(dir)

# Collect up source files
SET(SOURCE_FILES) # empty
SET(SOURCE_INCLUDE_FILES)
FOREACH(subdir ${DRUDETGNH_PLUGIN_SOURCE_SUBDIRS})
    FILE(GLOB src_files  ${CMAKE_CURRENT_SOURCE_DIR}/${subdir}/src/*.cpp)
    FILE(GLOB incl_files ${CMAKE_CURRENT_SOURCE_DIR}/${subdir}/src/*.h)
    SET(SOURCE_FILES         ${SOURCE_FILES}         ${src_files})   #append
    SET(SOURCE_INCLUDE_FILES ${SOURCE_INCLUDE_FILES} ${incl_files})

    ## Make sure we find these locally before looking in OpenMM/include if
    ## OpenMM was previously installed there.
    INCLUDE_DIRECTORIES(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/${subdir}/include)
ENDFOREACH(subdir)

# Create the library.

ADD_LIBRARY(${SHARED_DRUDETGNH_TARGET} SHARED ${SOURCE_FILES} ${SOURCE_INCLUDE_FILES} ${API_INCLUDE_FILES})
SET_TARGET_PROPERTIES(${SHARED_DRUDETGNH_TARGET}
    PROPERTIES COMPILE_FLAGS "-DDRUDETGNH_BUILDING_SHARED_LIBRARY ${EXTRA_COMPILE_FLAGS}"
    LINK_FLAGS "${EXTRA_COMPILE_FLAGS}")
TARGET_LINK_LIBRARIES(${SHARED_DRUDETGNH_TARGET} OpenMM OpenMMDrude)
INSTALL_TARGETS(/lib RUNTIME_DIRECTORY /lib ${SHARED_DRUDETGNH_TARGET})

# install headers
FILE(GLOB API_ONLY_INCLUDE_FILES "openmmapi/include/*.h")
INSTALL (FILES ${API_ONLY_INCLUDE_FILES} DESTINATION include)
FILE(GLOB API_ONLY_INCLUDE_FILES_INTERNAL "openmmapi/include/internal/*.h")
INSTALL (FILES ${API_ONLY_INCLUDE_FILES_INTERNAL} DESTINATION include/internal)

# Enable testing

OPTION(DRUDETGNH_BUILD_TESTS "Build the plugin C++ tests" OFF)
IF(DRUDETGNH_BUILD_TESTS)
    ENABLE_TESTING()
    ADD_SUBDIRECTORY(serialization/tests)
ENDIF()

# Build the implementations for different platforms

OPTION(DRUDETGNH_BUILD_REFERENCE_LIB "Build implementation for Reference" ON)
IF(DRUDETGNH_BUILD_REFERENCE_LIB)
    ADD_SUBDIRECTORY(platforms/reference)
ENDIF()

SET(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}")
FIND_PACKAGE(OpenCL QUIET)
IF(OPENCL_FOUND)
    SET(DRUDETGNH_BUILD_OPENCL_LIB ON CACHE BOOL "Build implementation for OpenCL")
ELSE(OPENCL_FOUND)
    SET(DRUDETGNH_BUILD_OPENCL_LIB OFF CACHE BOOL "Build implementation for OpenCL")
ENDIF(OPENCL_FOUND)
IF(DRUDETGNH_BUILD_OPENCL_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/platforms/opencl/CMakeLists.txt")
    ADD_SUBDIRECTORY(platforms/opencl)
ENDIF()

FIND_PACKAGE(CUDAToolkit QUIET)
IF(CUDAToolkit_FOUND)
    SET(DRUDETGNH_BUILD_CUDA_LIB ON CACHE BOOL "Build implementation for CUDA")
ELSE(CUDAToolkit_FOUND)
    SET(DRUDETGNH_BUILD_CUDA_LIB OFF CACHE BOOL "Build implementation for CUDA")
ENDIF(CUDAToolkit_FOUND)
IF(DRUDETGNH_BUILD_CUDA_LIB)
    FIND_PACKAGE(CUDAToolkit REQUIRED)
    ADD_SUBDIRECTORY(platforms/cuda)
ENDIF(DRUDETGNH_BUILD_CUDA_LIB)

# Build the Python API

FIND_PROGRAM(PYTHON_EXECUTABLE python)
FIND_PROGRAM(SWIG_EXECUTABLE swig)
IF(PYTHON_EXECUTABLE AND SWIG_EXECUTABLE)
    SET(DRUDETGNH_BUILD_PYTHON_WRAPPERS ON CACHE BOOL "Build wrappers for Python")
ELSE(PYTHON_EXECUTABLE AND SWIG_EXECUTABLE)
    SET(DRUDETGNH_BUILD_PYTHON_WRAPPERS OFF CACHE BOOL "Build wrappers for Python")
ENDIF(PYTHON_EXECUTABLE AND SWIG_EXECUTABLE)
IF(DRUDETGNH_BUILD_PYTHON_WRAPPERS)
    ADD_SUBDIRECTORY(python)
ENDIF(DRUDETGNH_BUILD_PYTHON_WRAPPERS)

