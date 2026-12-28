// code by jph
package ch.alpine.surich;

import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.List;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.alg.IterativePolicyEvaluation;
import ch.alpine.subare.alg.Random1StepTabularQPlanning;
import ch.alpine.subare.alg.ValueIteration;
import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.mc.FirstVisitPolicyEvaluation;
import ch.alpine.subare.pol.EquiprobablePolicy;
import ch.alpine.subare.pol.StepDigest;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.util.TabularSteps;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.ch04.rental.CarRental;
import ch.alpine.tensor.sca.Chop;

class SurichExperimentalTest {
  static List<DiscreteModel> discreteModels() {
    return SurichExperimental.filter(DiscreteModel.class);
  }

  @ParameterizedTest
  @MethodSource("discreteModels")
  void testValueIteration(DiscreteModel discreteModel) {
    if (discreteModel instanceof CarRental) // TODO for some reason this doesnt work
      return;
    assumeTrue(discreteModel instanceof ActionValueInterface);
    ValueIteration.solve(discreteModel, Chop._04);
    ActionValueIteration.solve(discreteModel, Chop._04);
  }

  @ParameterizedTest
  @MethodSource("discreteModels")
  void testIterativePolicyEvaluation(DiscreteModel discreteModel) {
    assumeFalse(discreteModel instanceof CarRental); // FIXME
    assumeTrue(discreteModel instanceof ActionValueInterface);
    IterativePolicyEvaluation ipe = new IterativePolicyEvaluation( //
        discreteModel, //
        EquiprobablePolicy.create(discreteModel));
    ipe.until(Chop._04);
  }

  @ParameterizedTest
  @MethodSource("discreteModels")
  void testRandom1(DiscreteModel discreteModel) {
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
    StepDigest stepDigest = Random1StepTabularQPlanning.of(discreteModel, qsa, ConstantLearningRate.one());
    for (int index = 0; index < 20; ++index)
      TabularSteps.batch(discreteModel, stepDigest);
  }

  @ParameterizedTest
  @MethodSource("discreteModels")
  void testFirstVisit(DiscreteModel discreteModel) {
    // TODO create random policy
    // Policy policy = PolicyType.GREEDY.bestEquiprobable(discreteModel, ref, null);
    FirstVisitPolicyEvaluation fvpe = new FirstVisitPolicyEvaluation( //
        discreteModel, null);
    // for (int count = 0; count < 100; ++count)
    // ExploringStarts.batch(discreteModel, policy, fvpe);
  }
}
