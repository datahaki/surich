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
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.lay.att.RopeSelfAttentionLayer;
import ch.alpine.subnet.lay.att.SelfAttentionLayer;
import ch.alpine.subnet.lay.cnv.Convolution1DLayer;
import ch.alpine.subnet.lay.emb.UnitVectorLayer;
import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.reg.NetRegularizations;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class RopeDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new RopeComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new RopeDemo().runStandalone();
  }
}

@ReflectionMarker
class RopeComponent extends NetTrainComponentSupplier {
  public final OptTask optTask = new OptTask();
  public Integer d_k = 24;
  public Boolean convBias = true;
  public Boolean rope = true;
  public Boolean causal = false;
  public Scalar l2 = RealScalar.of(0.001);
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
      // new LinearLayer(d_k, v));
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      //
      // RopeSelfAttentionLayer ropeAttentionLayer = RopeSelfAttentionLayer.of(v, d_k, causal);
      // ropeAttentionLayer.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(d_k, v);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // ropeAttentionLayer, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      //
      // int dHidden = d_k;
      // RopeSelfAttentionLayer attn1 = RopeSelfAttentionLayer.of(v, dHidden, causal);
      // attn1.netRegularization = L2Regularization.of(l2);
      // RopeSelfAttentionLayer attn2 = RopeSelfAttentionLayer.of(dHidden, dHidden, causal);
      // attn2.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(dHidden, v);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // attn1, //
      // attn2, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      //
      int kernelSize = 2;
      // adjust to length - 1 if Convolution1DLayer pads to preserve length
      int extractIndex = optTask.queryIndex() - kernelSize + 1;
      Convolution1DLayer conv1D = Convolution1DLayer.of(convBias, kernelSize, optTask.v, d_k);
      conv1D.setRegularization(NetRegularizations.l2(l2));
      TrainableNetLayer trainableNetLayer = rope //
          ? RopeSelfAttentionLayer.of(d_k, d_k, causal)
          : SelfAttentionLayer.of(d_k, d_k, causal);
      trainableNetLayer.setRegularization(NetRegularizations.l2(l2));
      NetLayer linearLayer = optLinearChain.create(d_k, optTask.numClasses());
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(optTask.v), //
          conv1D, //
          trainableNetLayer, //
          new ExtractLayer(extractIndex), //
          linearLayer);
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, this);
    }
  }
}
