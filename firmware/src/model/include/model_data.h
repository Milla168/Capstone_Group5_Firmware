// model_data.h
// The INT8 TFLite stitch model as a byte array (defined in model_data.cc so it is
// compiled once). Used by inference.cpp.

#pragma once

extern const unsigned char model_data[];
extern const unsigned int  model_data_len;
