// code by jph
package ch.alpine.surich;

import java.util.Objects;
import java.util.OptionalInt;
import java.util.Scanner;
import java.util.function.Function;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.red.FirstPosition;

public record ConsoleGame(Policy policy, Function<Tensor, String> stateToString, DiscreteQsa discreteQsa) {
  private void printInfo(Tensor state) {
    DiscreteModel discreteModel = policy.discreteModel();
    IO.println(stateToString.apply(state.negate()));
    Tensor actions = discreteModel.actions(state);
    IO.println("actions = " + actions);
    if (Objects.nonNull(discreteQsa))
      for (Tensor action : actions) {
        Scalar value = discreteQsa.value(state, action);
        IO.println("Qs(" + action + ") = " + value);
      }
  }

  public void runStandalone() {
    DiscreteModel discreteModel = policy.discreteModel();
    Tensor state = discreteModel.startStates().get(0);
    try (Scanner scanner = new Scanner(System.in)) {
      boolean pcbegin = false;
      {
        IO.println("who begins, enter 0 = pc, or 1 = user:");
        int intValue = scanner.nextInt();
        pcbegin = intValue == 0;
        IO.println("pcbegin=" + pcbegin);
      }
      while (true) {
        if (pcbegin) {
          IO.println("\u2012".repeat(30));
          {
            printInfo(state);
            Tensor pdf = policy.pdf(state);
            IO.println("policy " + pdf);
            Tensor action = policy.sample(state);
            IO.println("computer chooses " + action);
            StepRecord stepRecord = discreteModel.sample(state, action);
            state = stepRecord.nextState();
            if (stepRecord.isTerminal()) {
              if (Scalars.nonZero(stepRecord.reward()))
                IO.println("computer wins !");
              else
                IO.println("draw");
              break;
            }
          }
        }
        pcbegin = true;
        IO.println("\u2012".repeat(30));
        Tensor action = null;
        while (true) {
          printInfo(state);
          IO.println("Enter action:");
          int intValue = scanner.nextInt();
          action = RealScalar.of(intValue);
          Tensor actions = discreteModel.actions(state);
          OptionalInt optionalInt = FirstPosition.of(actions, action);
          if (optionalInt.isPresent())
            break;
          System.err.println("action does not exist, try again...");
        }
        StepRecord stepRecord = discreteModel.sample(state, action);
        state = stepRecord.nextState();
        if (stepRecord.isTerminal()) {
          if (Scalars.nonZero(stepRecord.reward()))
            IO.println("you win !");
          else
            IO.println("draw");
          break;
        }
      }
    }
    IO.println(stateToString.apply(state));
  }
}
