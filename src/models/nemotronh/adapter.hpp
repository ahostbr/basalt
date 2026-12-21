// src/models/nemotronh/adapter.hpp - the Nemotron-H adapter the model registry builds.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::nemotronh {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::nemotronh
