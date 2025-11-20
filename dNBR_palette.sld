<?xml version="1.0" encoding="UTF-8"?>
<StyledLayerDescriptor xmlns="http://www.opengis.net/sld" xmlns:sld="http://www.opengis.net/sld" xmlns:ogc="http://www.opengis.net/ogc" xmlns:gml="http://www.opengis.net/gml" version="1.0.0">
  <UserLayer>
    <sld:LayerFeatureConstraints>
      <sld:FeatureTypeConstraint/>
    </sld:LayerFeatureConstraints>
    <sld:UserStyle>
      <sld:Name>dNBR</sld:Name>
      <sld:FeatureTypeStyle>
        <sld:Rule>
          <sld:RasterSymbolizer>
            <sld:ChannelSelection>
              <sld:GrayChannel>
                <sld:SourceChannelName>1</sld:SourceChannelName>
              </sld:GrayChannel>
            </sld:ChannelSelection>
            <sld:ColorMap type="intervals">
              <sld:ColorMapEntry color="#3f6d36" quantity="-0.251" label="alto recrecimiento"/>
              <sld:ColorMapEntry color="#76b651" quantity="-0.10100000000000001" label="bajo recrecimiento"/>
              <sld:ColorMapEntry color="#01ba1c" quantity="0.099000000000000005" label="sin quemar"/>
              <sld:ColorMapEntry color="#ffee2f" quantity="0.26900000000000002" label="baja severidad"/>
              <sld:ColorMapEntry color="#f8914d" quantity="0.439" label="gravedad moderada-baja"/>
              <sld:ColorMapEntry color="#f52525" quantity="0.65900000000000003" label="gravedad moderada-alta"/>
              <sld:ColorMapEntry color="#840f94" quantity="1.3" label="quemadura alta severidad"/>
            </sld:ColorMap>
          </sld:RasterSymbolizer>
        </sld:Rule>
      </sld:FeatureTypeStyle>
    </sld:UserStyle>
  </UserLayer>
</StyledLayerDescriptor>
