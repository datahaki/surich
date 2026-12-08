// code by jph
package ch.alpine.subfit.sat;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.DropoutLayer;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.emb.UnitVectorLayer;
import ch.alpine.subnet.lay.lin.GRULayer;
import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class GRUDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new GRUComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new GRUDemo().runStandalone();
  }
}

@ReflectionMarker
class GRUComponent extends NetTrainComponentSupplier {
  public final OptTask optTask = new OptTask();
  public Scalar l2 = RealScalar.of(0.001);
  public Integer d_hidden = 16;
  public Scalar dropout_p = RealScalar.of(0.03);
  public final OptLinearChain optLinearChain = new OptLinearChain();

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends AttentionComponent {
    public InnerComponent() {
      super(seed, optTask);
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      NetLayer linearLayer = optLinearChain.create(d_hidden, optTask.v);
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(optTask.v), //
          new GRULayer(optTask.v, d_hidden), //
          new ExtractLayer(optTask.length - 1), //
          DropoutLayer.of(dropout_p), //
          linearLayer);
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, trainingData);
    }
  }
}
