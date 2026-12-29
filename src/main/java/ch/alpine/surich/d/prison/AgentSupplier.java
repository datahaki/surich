// code by jph
package ch.alpine.surich.d.prison;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

import ch.alpine.surich.d.pd.Agent;
import ch.alpine.surich.d.pd.EGreedyAgent;
import ch.alpine.surich.d.pd.GradientAgent;
import ch.alpine.surich.d.pd.OptimistAgent;
import ch.alpine.surich.d.pd.RandomAgent;
import ch.alpine.surich.d.pd.UCBAgent;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

enum AgentSupplier {
  ;
  public static final List<Supplier<Agent>> mixed = List.of( //
      // () -> new ConstantAgent(2, 0), //
      // () -> new ConstantAgent(2, 1), //
      TitForTatAgent::new, //
      () -> new RandomAgent(2), //
      () -> new EGreedyAgent(2, _ -> Rational.of(1, 5), "1/5"), //
      () -> new EGreedyAgent(2, i -> Rational.of(1, i.number().intValue() + 1), "1/i"), //
      () -> new GradientAgent(2, RealScalar.of(.1)), //
      () -> new OptimistAgent(2, RealScalar.of(6), RealScalar.of(.1)), //
      () -> new UCBAgent(2, RealScalar.of(1))) //
  ;

  public static List<Supplier<Agent>> getUCBs(double cLo, double cHi, int steps) {
    List<Supplier<Agent>> list = new ArrayList<>();
    for (double c = cLo; c <= cHi; c += (cHi - cLo) / (steps - 1)) {
      Scalar cs = RealScalar.of(c);
      list.add(() -> new UCBAgent(2, cs));
    }
    return list;
  }

  public static List<Supplier<Agent>> getOptimists(double cLo, double cHi, int steps) {
    List<Supplier<Agent>> list = new ArrayList<>();
    for (double c = cLo; c <= cHi; c += (cHi - cLo) / (steps - 1)) {
      Scalar cs = RealScalar.of(c);
      list.add(() -> new OptimistAgent(2, RealScalar.of(6), cs));
    }
    return list;
  }

  public static List<Supplier<Agent>> getEgreedyC(double cLo, double cHi, int steps) {
    List<Supplier<Agent>> list = new ArrayList<>();
    for (double c = cLo; c <= cHi; c += (cHi - cLo) / (steps - 1)) {
      Scalar cs = RealScalar.of(c);
      Supplier<Agent> sup = () -> new EGreedyAgent(2, _ -> cs, cs.toString());
      list.add(sup);
    }
    return list;
  }
}
