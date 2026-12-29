// code by jph
package ch.alpine.surich.d.bus;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ImagePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.util.gfx.StateActionRasters;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.img.ImageResize;
import ch.alpine.tensor.io.ImageFormat;
import ch.alpine.tensor.sca.Chop;

@ReflectionMarker
class AVI_Charger extends ShowManipulate {
  public Integer length = 24;
  public Integer amount = 3;
  public Integer capacity = 6;

  @Override
  public Show getShow() {
    Show show = new Show();
    {
      TripProfile tripProfile = new ConstantDrawTrip(length, amount);
      Charger charger = new Charger(tripProfile, capacity);
      DiscreteQsa ref = ActionValueIteration.solve(charger, Chop._04);
      ChargerRaster chargerRaster = new ChargerRaster(charger);
      Tensor tensor = StateActionRasters.qsaPolicy(chargerRaster, ref);
      show.add(ImagePlot.of(ImageFormat.of(tensor), ImageResize.DEGREE_0));
    }
    return show;
  }

  static void main() {
    new AVI_Charger().runStandalone();
  }
}
