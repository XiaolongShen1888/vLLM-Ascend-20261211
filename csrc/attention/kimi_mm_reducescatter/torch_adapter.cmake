# SPDX-License-Identifier: Apache-2.0
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${ASCEND_HOME_PATH}/include")
set(CMAKE_REQUIRED_LIBRARIES ascendcl acl_rt hccl hcomm)
set(CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_HOME_PATH}/lib64")
check_cxx_source_compiles("
  #include <acl/acl.h>
  #include <hccl/hccl.h>
  #include <hccl/hccl_comm.h>
  int main() {
    HcclComm comm = nullptr;
    uint32_t rank = 0;
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI graph = nullptr;
    return HcclCommGetHandleWithName(nullptr, &comm)
        + HcclGetRankId(comm, &rank) + HcclGetRankSize(comm, &rank)
        + HcclAllGather(nullptr, nullptr, 1, HCCL_DATA_TYPE_INT32, comm, nullptr)
        + aclmdlRICaptureGetInfo(nullptr, &status, &graph);
  }
" HAVE_KIMI_HCCL_BOOTSTRAP_APIS)
if(NOT HAVE_KIMI_HCCL_BOOTSTRAP_APIS)
  cmake_pop_check_state()
  return()
endif()

target_sources(vllm_ascend_C PRIVATE "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_KIMI_HCCL_BOOTSTRAP)
target_link_libraries(vllm_ascend_C PRIVATE hccl hcomm acl_rt)

set(CMAKE_REQUIRED_LIBRARIES ascendcl acl_rt)
check_cxx_source_compiles("
  #include <acl/acl.h>
  #include <acl/acl_rt.h>
  #include <cstdint>
  int main() {
    char key[256] = {};
    int32_t pid = 0;
    int64_t cores = 0;
    void* imported = nullptr;
    return aclrtIpcMemGetExportKey(nullptr, 0, key, sizeof(key), ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION)
        + aclrtIpcMemSetAttr(key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK, 3)
        + aclrtGetDeviceInfo(0, ACL_DEV_ATTR_AICORE_CORE_NUM, &cores)
        + aclrtGetDeviceInfo(0, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores)
        + aclrtDeviceGetBareTgid(&pid)
        + aclrtIpcMemSetImportPid(key, &pid, 1)
        + aclrtIpcMemImportByKey(&imported, key, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS)
        + aclrtIpcMemClose(key);
  }
" HAVE_KIMI_MM_REDUCESCATTER_APIS)
cmake_pop_check_state()
if(HAVE_KIMI_MM_REDUCESCATTER_APIS)
  target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER)
endif()
