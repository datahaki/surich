// code by jph
package ch.alpine.surich.ch01.tic;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChains;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.cicada.los.LossType;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.io.Primitives;

@ReflectionMarker
class TicTacToeParam {
  public ElementwiseLayers between = ElementwiseLayers.RELU;
  public Tensor dims = Tensors.vector(32, 32);
  public LossType lossType = LossType.SQUARED;
  public NetOptimizers netOptimizers = NetOptimizers.ADAM_W;
  public Scalar eta = RealScalar.of(0.01);
  public Integer episodeCount = 3000;
  public Scalar p_explore = RealScalar.of(0.2);

  public NetModel create() {
    Tensor d_chain = Join.of(Tensors.vector(9), dims, Tensors.vector(9)); // dim 1 -> ... -> 2-actions
    NetLayer netLayer = NetChains.linear(between, Primitives.toIntArray(d_chain));
    return new NetModel(netLayer, lossType.lossFunction);
  }

  public NetOptimizer netOptimizer(NetLayer netLayer) {
    return netOptimizers.with(eta).apply(netLayer);
  }
}
