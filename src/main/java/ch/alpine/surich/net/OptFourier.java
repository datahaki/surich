// code by jph
package ch.alpine.surich.net;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.net.lay.FourierLayer;
import ch.alpine.subare.net.lay.NetLayer;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
public class OptFourier {
  public Integer numFreq = 40;
  public Scalar sigma = RealScalar.of(10);

  public NetLayer create(int d_in) {
    return new FourierLayer(d_in, numFreq, sigma);
  }

  public int d_out() {
    return 2 * numFreq;
  }
}
