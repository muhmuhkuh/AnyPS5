# libSceAgcDriver

## change [frame capture late GPU write grant]

- [frame capture late GPU write grant](../../../core/libs/prx/libSceAgcDriver/Execution/src/FrameCapture.cpp) (libSceAgcDriver) - the capture stores one flat range table without per-call boundaries, and the reader ORs the access bits of records that share an address, size and kind. A GPU write grant given to an already recorded range after earlier frames is therefore restored at the start of replay, not at the call that received it, so earlier replayed calls see the range as GPU-writable. Applying it at its own call needs a range-update call record, which changes the calls format.
