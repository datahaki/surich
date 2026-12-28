// code by jph
package ch.alpine.surich;

import java.util.HashSet;
import java.util.Set;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

public enum AllStatesBuilder {
  ;
  public static Set<Tensor> stateSet(DiscreteModel discreteModel) {
    Set<Tensor> states = new HashSet<>();
    Tensor next = discreteModel.startStates();
    for (Tensor state : next)
      states.add(state);
    while (!Tensors.isEmpty(next)) {
      Tensor prev = next;
      next = Tensors.empty();
      for (Tensor state : prev) {
        for (Tensor action : discreteModel.actions(state)) {
          StepRecord stepRecord = discreteModel.sample(state, action);
          states.add(stepRecord.nextState());
          if (!stepRecord.isTerminal())
            next.append(stepRecord.nextState());
        }
      }
    }
    return states;
  }

  public static Tensor allStates(DiscreteModel discreteModel) {
    Set<Tensor> set = stateSet(discreteModel);
    return Tensor.of(set.stream(), set.size()).unmodifiable();
  }
}
