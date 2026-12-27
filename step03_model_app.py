"""
交互页面模块
"""
import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
import os, urllib.request
from matplotlib import font_manager

font_path = os.path.join(os.path.dirname(__file__), "NotoSansCJKsc-Regular.otf")
if not os.path.exists(font_path):
    urllib.request.urlretrieve(
        "https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
        font_path
    )
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=font_path).get_name()]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.formatter.use_mathtext"]=True
st.set_page_config(page_title="术中术后预测模型", layout="wide")
st.title("术中术后多任务预测模型")
model_label_dict={"cycle":{0:"术后循环稳定",1:"术后循环不稳定"},"digest":{0:"术后无消化问题",1:"术后有消化问题"},
                  "have_R":{0:"术中呼吸无异常",1:"术中氧饱可能小于95%"},"pain":{0:"术后无疼痛风险",1:"术后有疼痛风险"},
                  "safety":{0:"术后生命安全存在风险",1:"术后生命安全无风险"},"no_R":{0:"术中呼吸无异常",1:"术中氧饱可能小于95%",
                2:"术中氧饱可能小于95%且呼吸末二氧化碳异常",3:"术中血压高"},"ph":{0:"术中酸碱平衡正常",1:"术中存在代谢性碱中毒风险",
                2:"术中存在代谢性酸中毒风险",3:"术中存在呼吸性酸中毒风险",4:"术中存在呼吸性碱中毒风险",5:"术中存在酸碱失代偿紊乱风险"},
                "mbp":{0:"术中血压正常",1:"术中血压波动大",2:"术中血压低",3:"术中血压高"}}
name_mapping={"cycle":"术后循环","digest":"术后消化功能","have_R":"术中呼吸（自主）","no_R":"术中呼吸（无自主）",
              "pain":"术后疼痛","safety":"术后患者安全","ph":"术中血气","mbp":"术中血压"}
feature_name_map={"BMI":"体重指数","age":"年龄","albumin":"白蛋白（g/dL）","alp":"碱性磷酸酶（IU/L）","chloride":"氯离子（mmol/L）",
                  "asa":"ASA分级","ast":"天门冬氨酸氨基转移酶（IU/L）","bun":"血尿素氮（mg/dL）","crp":"C反应蛋白（mg/dL）",
                  "ck":"肌酸激酶（IU/L）","ckmb":"肌酸激酶同工酶（ug/L）","creatinine":"肌酐（mg/dL）","glucose":"血糖（mg/dL）",
                  "ecmo":"是否使用体外膜肺氧合","emop":"是否急诊","fibrinogen":"纤维蛋白原（mg/dL）","hct":"红细胞压积（%）",
                  "hb":"血红蛋白（g/dL）","hba1c":"糖化血红蛋白（%）","hco3":"碳酸氢根（mmol/L）","lymphocyte":"淋巴细胞占比（%）",
                  "hr":"心率（/min）","nibp_mbp":"动脉压（mmHg）","ica":"钙离子（mmol/L）","ph":"酸碱度","nibp_sbp":"收缩压（mmHg）",
                  "nibp_dbp":"舒张压（mmHg）","sex":"性别","potassium":"血钾（mmol/L）","total_bilirubin":"总胆红素（mg/dL）",
                  "seg":"中性粒细胞比例（%）","wbc":"白细胞计数（/nL）","spo2":"氧饱（%）","vent":"是否使用呼吸机","antype":"麻醉方式",
                  "iabp":"是否使用主动脉球囊","rr":"呼吸（/min）","height":"身高（cm）","weight":"体重（kg）"}
base_dir=Path(__file__).resolve().parents[2]
model_dir=base_dir/"model"
rules_path=model_dir/"label_rules.pkl"
all_model_names=["cycle","digest","have_R","no_R","pain","safety","ph","mbp"]
@st.cache_resource
def load_resource():
    label_rules=joblib.load(rules_path)
    models={}
    for model_name in all_model_names:
        model_path=model_dir/f"{model_name}_model.pkl"
        models[model_name]=joblib.load(model_path)
    return models,label_rules
models_pkg,label_rules=load_resource()
all_features=set()
global_cat_mapping={}
for name,pkg in models_pkg.items():
    if "features" in pkg:
        all_features.update(pkg["features"])
        if "cat_features_mapping" in pkg:
            for k,v in pkg["cat_features_mapping"].items():
                global_cat_mapping[k]=v
all_features=sorted(list(all_features))
categorical_options={}
if isinstance(label_rules,list):
    for rule in label_rules:
        if rule["type"]=="categorical":
            feat=rule["item"]
            if feat not in categorical_options:
                categorical_options[feat]=[]
            if rule.get("value") is not None:
                val=str(rule.get("value"))
                if val not in categorical_options[feat]:
                    categorical_options[feat].append(val)
elif isinstance(label_rules,pd.DataFrame):
    cat_df=label_rules[label_rules["type"]=="categorical"]
    for feat,group in cat_df.groupby("item"):
        categorical_options[feat]=[str(v) for v in group["value"].dropna().unique()]
def map_input_to_label(feature_name,value,rules,user_sex=None):
    if isinstance(rules,pd.DataFrame):
        rules_for_feature=rules[rules["item"]==feature_name].to_dict('records')
    else:
        rules_for_feature=[r for r in rules if r["item"]==feature_name]
    if not rules_for_feature:return None
    if value is None or pd.isna(value):
        for rule in rules_for_feature:
            if rule.get("value") is None:
                return rule["label"]
            return None
    for rule in rules_for_feature:
        rule_type=rule["type"]
        if rule_type=="categorical":
            if str(value)==str(rule["value"]):
                return rule["label"]
            elif rule_type in ["numeric","numeric_sex"]:
                lower,upper=rule.get('lower'),rule.get('upper')
                lower_f,upper_f=rule.get("lower_F"),rule.get("upper_F")
                lower_m,upper_m=rule.get("lower_M"),rule.get("upper_M")
                if lower_f is not None or lower_m is not None:
                    if user_sex=="F" and lower_f is not None and upper_f is not None:
                        if lower_m<=value<=upper_m:return rule["label"]
                    elif user_sex=="M" and lower_m is not None and upper_m is not None:
                        if lower_m<=value<=upper_m:return rule["label"]
                    else:
                        if lower is not None and upper is not None:
                            if lower<=value<=upper:return rule["label"]
                return None
st.subheader("步骤1 选择预测项目")
other_options=[k for k in models_pkg.keys() if k not in ["have_R","no_R"]]
selected_others=st.pills("点击选择预测项目（可多选）：",options=list(other_options),default=[],selection_mode="multi",
                         format_func=lambda x: name_mapping.get(x,x))
st.write("根据麻醉方式选择术中呼吸预测模型（单选）：")
st.info("提示：请根据术中是否有自主呼吸选择预测模型，不要与麻醉方式相冲突")
breath_choice=st.radio(label="术中呼吸预测模型选项",options=["have_R","no_R","无"],format_func=lambda x: name_mapping.get(x,x) if
                       x!="无" else "不预测术中呼吸",horizontal=True,label_visibility="collapsed")
selected_models=selected_others.copy()
if breath_choice =="have_R":
    selected_models.append("have_R")
elif breath_choice =="no_R":
    selected_models.append("no_R")
if not selected_models:
    st.warning("请至少选择一个预测项目以继续")
    st.stop()
required_features=set()
for mod in selected_models:
    if mod in models_pkg:
        required_features.update(models_pkg[mod]["features"])
        required_features.add("height")
        required_features.add("weight")
st.subheader("步骤2 输入患者特征")
st.info("提示：手动输入数字项目若缺失，右侧勾选缺失")
missing_display=[]
with st.form("patient_input_form"):
    cols=st.columns(4)
    user_inputs={}
    user_sex="F"
    col_h_w=st.columns(2)
    exclude_features=["nibp_mbp","BMI"]
    features_to_show=sorted([f for f in required_features if f not in exclude_features])
    for i,feature in enumerate(features_to_show):
        col=cols[i%4]
        is_required=True
        display_name=feature_name_map.get(feature,feature)
        label_text=f"{display_name}"
        with col:
            if feature=="sex":
                sex_display_map = {"F":"女性","M":"男性"}
                user_sex=st.selectbox(label_text,["F","M"],format_func=lambda x:sex_display_map.get(x,x),key=f"input_{feature}")
                user_inputs[feature]=user_sex
            elif feature in categorical_options:
                options=categorical_options[feature]
                asa_display_map={"1.0":"ASAI级","2.0":"ASAII级","3.0":"ASAIII级","4.0":"ASAIV级","5.0":"ASAV级"}
                ecmo_display_map={"0.0":"未使用","1.0":"使用"}
                emop_display_map={"0.0":"平诊","1.0":"急诊"}
                vent_display_map={"0.0":"未使用","1.0":"使用"}
                iabp_display_map={"0.0":"未使用","1.0":"使用"}
                antype_display_map={"General":"全身麻醉","MAC":"监护麻醉","Neuraxial":"椎管内麻醉","Regional":"区域麻醉"}
                if feature=="asa":
                    val=st.selectbox(label_text,options,format_func=lambda x:asa_display_map.get(x,x),key=f"input_{feature}")
                if feature=="ecmo":
                    val=st.selectbox(label_text,options,format_func=lambda x:ecmo_display_map.get(x,x),key=f"input_{feature}")
                if feature=="emop":
                    val=st.selectbox(label_text,options,format_func=lambda x:emop_display_map.get(x,x),key=f"input_{feature}")
                if feature=="vent":
                    val=st.selectbox(label_text,options,format_func=lambda x:vent_display_map.get(x,x),key=f"input_{feature}")
                if feature=="antype":
                    val = st.selectbox(label_text, options, format_func=lambda x:antype_display_map.get(x, x),key=f"input_{feature}")
                if feature=="iabp":
                    val=st.selectbox(label_text,options,format_func=lambda x:iabp_display_map.get(x, x),key=f"input_{feature}")
                user_inputs[feature]=val
            else:
                sub_col1,sub_col2=st.columns([3,1])
                with sub_col1:
                    val=st.number_input(f"{display_name}",value=None,step=None,key=f"val_{display_name}")
                with sub_col2:
                    is_missing=st.checkbox("缺失",key=f"missing_{feature}")
                    if is_missing:
                        user_inputs[feature]=None
                    else:
                        user_inputs[feature]=val
                        if val is None:
                            missing_display.append(display_name)
    submit_button=st.form_submit_button("进行预测",use_container_width=True)
if submit_button:
    if missing_display:
        st.warning(f"请输入数据，或勾选缺失：{','.join(missing_display)}")
    else:
        dbp = user_inputs.get("nibp_dbp", 0.0)
        sbp = user_inputs.get("nibp_sbp", 0.0)
        if dbp and sbp:
            mbp_val = (sbp + 2 * dbp) / 3
            user_inputs["nibp_mbp"] = round(mbp_val, 2)
        else:
            user_inputs["nibp_mbp"] = 0.0
        h=user_inputs.get("height", 0.0)
        w=user_inputs.get("weight", 0.0)
        if h>=0 and w>=0:
            h_m=h/100.0
            user_inputs["BMI"]=round(w/(h_m**2),2)
        else:
            user_inputs["BMI"]=0.0
        st.success(f"预测完成！本次自动计算的平均动脉压（mbp）为{user_inputs['nibp_mbp']}mmHg,体重指数（BMI）为{user_inputs['BMI']}")
        processed_inputs={}
        for featutre,raw_val in user_inputs.items():
            mapped_val=map_input_to_label(featutre,raw_val,label_rules,user_sex)
            if mapped_val is not None:
                processed_inputs[featutre]=mapped_val
            else:
                if isinstance(raw_val,str):
                    processed_inputs[featutre]=-1
                else:
                    processed_inputs[featutre]=raw_val
        tabs=st.tabs([f"{name_mapping.get(name,name)}预测结果" for name in selected_models])
        for tab,model_name in zip(tabs,selected_models):
            with tab:
                actual_model_name=model_name
                pkg=models_pkg[actual_model_name]
                model=pkg["model"]
                model_features=pkg["features"]
                threshold=pkg.get("best_threshold",0.5)
                current_dict=model_label_dict.get(actual_model_name,{})
                df_input=pd.DataFrame([processed_inputs])[model_features]
                for col in df_input.columns:
                    df_input[col]=pd.to_numeric(df_input[col],errors="coerce")
                    df_input=df_input.fillna(-1.0)
                cat_map = pkg.get("cat_features_mapping", {})
                for feature in df_input.columns:
                    if feature == 'age':
                        continue
                    cats=cat_map.get(feature)
                    if cats is not None:
                        df_input[feature]=pd.Categorical(df_input[feature].astype(int),categories=cats)
                    else:
                        df_input[feature]=df_input[feature].astype('category')
                print(df_input.dtypes.to_dict())
                proba=model.predict_proba(df_input)[0]
                is_multiclass=len(model.classes_)>2
                if not is_multiclass:
                    risk_prob=proba[1]
                    if risk_prob>threshold:
                        pred_class=1
                        pred_text = current_dict.get(1, "阳性")
                    else:
                        pred_class=0
                        pred_text = current_dict.get(0, "阴性")
                    target_class_name = current_dict.get(1, "1")
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(df_input)
                    if isinstance(shap_values,list):
                        sv=shap_values[1][0]
                    else:
                        if len(shap_values.shape)==3:
                            sv=shap_values[0,:,1]
                        else:
                            sv=shap_values[0]
                    if isinstance(explainer.expected_value,(list,np.ndarray)):
                            base_val=explainer.expected_value[1]
                    else:
                        base_val=explainer.expected_value
                else:
                    max_idx=np.argmax(proba)
                    pred_class=model.classes_[max_idx]
                    pred_text=current_dict.get(pred_class,f"未知结果{pred_class}")
                    target_class_name =pred_text
                    explainer=shap.Explainer(model)
                    shap_values=explainer.shap_values(df_input)
                    class_idx=list(model.classes_).index(pred_class)
                    if isinstance(shap_values,list):
                            sv=shap_values[class_idx][0]
                    else:
                        sv=shap_values[0,:,class_idx]
                    if isinstance(explainer.expected_value,(list,np.ndarray)):
                        base_val=explainer.expected_value[class_idx]
                    else:
                        base_val=explainer.expected_value
                col_res,col_explain,col_shap=st.columns([1,1,2])
                with col_res:
                    if not is_multiclass:
                        st.write(f"**预测结论**")
                        st.subheader(pred_text)
                        st.markdown("**预测状态**")
                        st.subheader(pred_text)
                        st.write(f"**概率：{risk_prob:.2%}**")
                        st.caption(f"*(当前阈值：{threshold:.2%})*")
                    else:
                        st.write("**预测结论**")
                        st.subheader(pred_text)
                        st.write("**各类别概率**")
                        for cls,p in zip(model.classes_,proba):
                            cls_name=current_dict.get(cls,f"类别{cls}")
                            st.progress(float(p),text=f"{cls_name}:{p:.2%}")
                with col_explain:
                    st.info("**如何解读SHAP瀑布图**")
                    st.markdown("""
                    shap瀑布图展示了**各个指标**如何影响预测结果并走向最终结论。
                    * **基准值E[f(x)]**：底部的E[f(x)]的值为模型在所有样本上的平均预测值，非直接概率，但所有特征在该基础上进行加减。
                    * **红色条块（正值）**：表示该特征增加了最终结论的发生概率，向右延伸越多，表示增加最终结论的概率越大。
                    * **蓝色条块（负值）**：表示该特征降低了最终结论的可能性，向左延伸越多，表示降低最终结论的概率越大。
                    * **shap瀑布图阅读顺序**:顺着最下方的E[f(x)]往上看，红蓝条块相互抵消，最终落在最顶端的预测值处f（x）。
                    """)
                    st.caption("注：仅展示了预测概率最高的结果的SHAP瀑布图")
                with col_shap:
                    st.markdown(f"### SHAP瀑布图（展示结果：{target_class_name})")
                    translated_features=[feature_name_map.get(f,f) for f in model_features]
                    explanation=shap.Explanation(values=sv,base_values=base_val,feature_names=translated_features)
                    fig = plt.figure(figsize=(10, 6))
                    shap.plots.waterfall(explanation, max_display=20, show=False)
                    st.pyplot(fig,use_container_width=True)
                    plt.close(fig)


