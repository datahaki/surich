// code by jph
package ch.alpine.surich.ch01.tic;

import java.util.Scanner;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.Chop;

enum TicTacToePlay {
  INSTANCE;

  private final TicTacToe ticTacToe = new TicTacToe();
  private final DiscreteQsa optimalQsa = ActionValueIteration.solve(ticTacToe, Chop._03);

  public void printInfo(Tensor state) {
    IO.println(TicTacToe.toString(state.negate()));
    Tensor actions = ticTacToe.actions(state);
    IO.println("actions = " + actions);
    for (Tensor action : actions) {
      Scalar value = optimalQsa.value(state, action);
      IO.println("Qs(" + action + ") = " + value);
    }
  }

  public void runStandalone() {
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policyType = PolicyType.GREEDY.bestEquiprobable(ticTacToe, optimalQsa, sac);
    Tensor state = ticTacToe.startStates().get(0);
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
            Tensor pdf = policyType.pdf(state);
            IO.println("policy " + pdf);
            Tensor action = policyType.sample(state);
            IO.println("computer chooses " + action);
            StepRecord stepRecord = ticTacToe.sample(state, action);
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
        {
          printInfo(state);
          IO.println("Enter action:");
          int intValue = scanner.nextInt();
          Tensor action = RealScalar.of(intValue);
          StepRecord stepRecord = ticTacToe.sample(state, action);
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
    }
    IO.println(TicTacToe.toString(state));
  }

  static void main() {
    INSTANCE.runStandalone();
  }
}
