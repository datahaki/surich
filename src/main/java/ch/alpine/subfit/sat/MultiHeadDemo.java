// code by jph
package ch.alpine.subfit.sat;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.att.MultiHeadSelfAttentionLayer;
import ch.alpine.subnet.lay.emb.UnitVectorLayer;
import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class MultiHeadDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new CountingComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new MultiHeadDemo().runStandalone();
  }
}

@ReflectionMarker
class CountingComponent extends NetTrainComponentSupplier {
  public final OptTask optTask = new OptTask();
  public Integer d_k = 16;
  public Boolean causal = false;
  public Scalar l2 = RealScalar.of(0.001);
  public Integer numHeads = 2;
  public Integer d_head = 8;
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
      // SelfAttentionLayer selfAttentionLayer = SelfAttentionLayer.of(v, d_k, causal);
      // selfAttentionLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // selfAttentionLayer, //
      // new ExtractLayer(length - 1), //
      // new LinearLayer(d_k, length - 1)); // {0,1,...,length-2}
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      ////////////
      // int numClasses = length - 1; // counts 0 .. length - 2
      // RopeSelfAttentionLayer attentionLayer = RopeSelfAttentionLayer.of(v, d_k, false);
      // attentionLayer.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(d_k, numClasses);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // attentionLayer, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      //////////////
      // int numClasses = length - 1;
      // MultiHeadSelfAttentionLayer attentionLayer = MultiHeadSelfAttentionLayer.of(v, numHeads, d_head, false);
      // attentionLayer.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(numHeads * d_head, numClasses);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // attentionLayer, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      int numClasses = optTask.numClasses();
      int extractIndex = optTask.queryIndex();
      MultiHeadSelfAttentionLayer attentionLayer = MultiHeadSelfAttentionLayer.of(optTask.v, numHeads, d_head, false);
      attentionLayer.netRegularization = L2Regularization.of(l2);
      NetLayer linearLayer = optLinearChain.create(optTask.v, numClasses);
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(optTask.v), //
          attentionLayer, //
          new ExtractLayer(extractIndex), //
          linearLayer);
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, trainingData);
    }
  }
}
