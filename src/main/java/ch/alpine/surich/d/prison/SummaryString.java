// code by jph
package ch.alpine.surich.d.prison;

import ch.alpine.surich.d.pd.Agent;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.io.DecimalForm;

enum SummaryString {
  ;
  public static String of(Agent agent) {
    int rnd = agent.getRandomizedDecisionCount();
    Scalar avg = DecimalForm._3.apply(agent.getRewardAverage());
    return String.format("%25s  %s  %5d RND", //
        agent, avg, rnd);
  }
}
