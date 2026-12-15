// code by jph
package ch.alpine.surich.ch06.windy;

import ch.alpine.bridge.pro.VoidProvider;
import ch.alpine.subare.alg.ValueIteration;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.util.EpisodeKickoff;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.Chop;

/** reproduces Figure 6.4 on p.139 */
enum VI_Windygrid implements VoidProvider {
  FOUR(Windygrid.createFour()),
  KING(Windygrid.createKing()),;

  private final Windygrid windygrid;

  private VI_Windygrid(Windygrid windygrid) {
    this.windygrid = windygrid;
  }

  @Override
  public Void runStandalone() {
    ValueIteration vi = new ValueIteration(windygrid);
    vi.untilBelow(Chop._03);
    final Tensor values = vi.vs().values();
    System.out.println(values);
    Policy policy = PolicyType.GREEDY.bestEquiprobable(windygrid, vi.vs(), null);
    EpisodeInterface episodeInterface = EpisodeKickoff.single(windygrid, policy);
    while (episodeInterface.hasNext()) {
      StepRecord stepRecord = episodeInterface.step();
      System.out.println(stepRecord.prevState() + " + " + stepRecord.action() + " -> " + stepRecord.nextState());
    }
    return null;
  }

  static void main() {
    FOUR.runStandalone();
    KING.runStandalone();
  }
}
