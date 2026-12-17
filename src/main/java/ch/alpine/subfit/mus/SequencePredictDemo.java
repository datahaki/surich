// code by jph
package ch.alpine.subfit.mus;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.AttentionTrainComponent;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.TrainingDataCreator;
import ch.alpine.subnet.lay.DropoutLayer;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.lin.GRULayer;
import ch.alpine.subnet.lay.lin.LinearLayer;
import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.reg.NetRegularizations;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class SequencePredictDemo extends BaseNetDemo {
  public Integer samples = 200;
  public Integer d_hidden = 16;
  public Scalar dropout_p = RealScalar.of(0.03);
  public Scalar l2 = RealScalar.of(0.03);
  public final PiecePartDataCreator piecePartDataCreator = new PiecePartDataCreator();

  @Override
  protected NetTrainComponent createNetTrainComponent() {
    return new InnerComponent(piecePartDataCreator);
  }

  class InnerComponent extends AttentionTrainComponent {
    public InnerComponent(TrainingDataCreator trainingDataCreator) {
      super(seed, trainingDataCreator);
    }

    @Override
    public NetModelData createNetModelData() {
      int v = 24;
      LinearLayer linearLayer = new LinearLayer(d_hidden, v);
      linearLayer.setRegularization(NetRegularizations.l2(l2));
      NetLayer netLayer = NetChain.join( //
          new GRULayer(v, d_hidden), //
          new ExtractLayer(piecePartDataCreator.length - 1), //
          DropoutLayer.of(dropout_p), //
          linearLayer);
      NetModel netModel = NetModels.logits(netLayer);
      return new NetModelData(netModel, this);
    }
  }

  static void main() {
    new SequencePredictDemo().runStandalone();
  }
}
