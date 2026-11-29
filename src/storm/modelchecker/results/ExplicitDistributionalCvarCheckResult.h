#pragma once

#include <memory>
#include <utility>

#include "storm/modelchecker/results/ExplicitDistributionalCheckResult.h"
#include "storm/modelchecker/results/ExplicitQuantitativeCheckResult.h"

namespace storm {
namespace modelchecker {

/*!
 * A quantitative CVaR result with a selected distribution for presentation.
 */
template<typename ValueType>
class ExplicitDistributionalCvarCheckResult : public ExplicitQuantitativeCheckResult<ValueType> {
   public:
    using DistributionMap = typename ExplicitDistributionalCheckResult<ValueType>::distribution_map_type;

    ExplicitDistributionalCvarCheckResult(storm::storage::sparse::state_type state, ValueType const& value, DistributionMap&& distributions)
        : ExplicitQuantitativeCheckResult<ValueType>(state, value), distributionResult(std::move(distributions)) {}

    std::unique_ptr<CheckResult> clone() const override {
        return std::make_unique<ExplicitDistributionalCvarCheckResult<ValueType>>(*this);
    }

    void filter(QualitativeCheckResult const& filter) override {
        ExplicitQuantitativeCheckResult<ValueType>::filter(filter);
        distributionResult.filter(filter);
    }

    ExplicitDistributionalCheckResult<ValueType> const& getDistributionResult() const {
        return distributionResult;
    }

   private:
    ExplicitDistributionalCheckResult<ValueType> distributionResult;
};

}  // namespace modelchecker
}  // namespace storm
