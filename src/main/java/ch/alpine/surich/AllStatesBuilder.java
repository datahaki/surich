// code by jph
package ch.alpine.surich;

import java.util.HashSet;
import java.util.Set;

import ch.alpine.extern.DequeSet;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.Tensor;

public enum AllStatesBuilder {
  ;
  public static Set<Tensor> stateSet(DiscreteModel discreteModel) {
    DequeSet<Tensor> dequeSet = new DequeSet<>(discreteModel.startStates().stream().toList());
    Set<Tensor> terminal = new HashSet<>();
    while (!dequeSet.isEmpty()) {
      Tensor state = dequeSet.poll();
      if (!terminal.contains(state))
        for (Tensor action : discreteModel.actions(state)) {
          StepRecord stepRecord = discreteModel.sample(state, action);
          dequeSet.digest(stepRecord.nextState());
          if (stepRecord.isTerminal())
            terminal.add(stepRecord.nextState());
        }
    }
    return dequeSet.set();
  }

  public static Tensor allStates(DiscreteModel discreteModel) {
    Set<Tensor> set = stateSet(discreteModel);
    return Tensor.of(set.stream(), set.size()).unmodifiable();
  }
}
