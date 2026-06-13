import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info

model_path = "trained/models/paths"
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

from transformers import Qwen2_5_VLForConditionalGeneration
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True)
model.eval()

#image_path = "/home/semlab/SEM/yemo/CoAT_Project/code/CoAT/data-example/GOOGLE_APPS-523638528775825151/GOOGLE_APPS-523638528775825151_0.png"
prompt = "<image>\nUSER_REQUEST: install app \"Grab\"\n\nHISTORY_ACTIONS: press the home button, scroll up, click on the Play Store app located at the middle-lower part of the screen.\n\nPREV_ACTION_RESULT: By doing so, the user has accessed the Google Play Store where applications can be searched for, downloaded, and installed. The reason for this action is that Grab, being an app, can be found and installed onto the device through the Play Store platform.\n\nSCREEN_CONTENT: This is a screenshot of the Google Play Store app page for \"Spotify: Music and Podcasts,\" which is already installed on the device, as indicated by the green \"Open\" button. Below the app's title, there is a section titled \"You might also like\" featuring workout and weight loss apps, and a \"Similar apps\" section showcasing other music and podcast apps like \"Amazon Music,\" \"Deezer,\" and \"TIDAL Music.\" Additionally, the lower part of the screen shows \"Spotify Kids\" and \"Spotify for Artists\" as related apps by the same developer. The top bar shows the time as 3:19 and that the device is connected to Wi-Fi with a good signal strength.\n\nYou should return your thoughts, brief description about the output action, and final action to the given question.\nReturn the thinking process in <think>...</think>, brief description about the action in the <next>...</next>, and the action in <action>...</action> tags in json format."

root = "android_in_the_zoo/train/cloned_paths"

test = {
    "id": "7328980327729564565_0",
    "image": "install/INSTALL-7328980327729564565/INSTALL-7328980327729564565_0.png",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nUSER_REQUEST: install app \"Grab\"\n\nSCREEN_CONTENT: This screenshot shows the interface of an email composition screen, most likely from a mobile email application. The \"From\" field indicates that the email sender's address is already filled in. The \"To\" field is currently selected, waiting for the user to enter the recipient's email address. The subject line and the main body area of the email, labeled \"Compose email,\" are blank and ready for input. There are icons for additional options and settings at the top of the screen.\n\nUI ELEMENTS:\n[0] ICON_SEND\n[1] ICON_THREE_DOTS\n[2] ICON_ARROW_BACKWARD\n[3] ICON_PAPERCLIP\n[4] TEXT: \"Compose\"\n[5] TEXT: \"From\"\n[6] TEXT: \"tau.elliebrennan.1654798856748@gmail.com\"\n[7] ICON_V_DOWNWARD\n[8] TEXT: \"To\"\n[9] TEXT: \"Subject\"\n[10] TEXT: \"Compose email\"\n[11] ICON_V_BACKWARD\n[12] ICON_NAV_BAR_RECT\n[13] ICON_NAV_BAR_CIRCLE\n\nYou should return your thoughts, brief description about the output action, and final action to the given question.\nWhen clicking on UI elements, please use the element numbers like [0], [1], [2] etc. in your response.\nReturn the thinking process in <think>...</think>, brief description about the action in the <next>...</next>, and the action in <action>...</action> tags in json format."
      },
      {
        "from": "gpt",
        "value": "<think>Since the current screen shows an email composition interface and does not provide a way to install an app, I should exit this application and navigate to the smartphone's app store to search for and install the \"Grab\" app. Possible actions are to exit the email app and then proceed with app installation steps from the appropriate app store on the device.</think>\n<next>press the home button</next>\n<action>{\"ACTION\": \"press_home\", \"ARGS\": {}}</action>"
      }
    ]
  }

image_path = root + "/" + test["image"]
prompt = test["conversations"][0]["value"].replace("<image>\n", "")

print(prompt)

messages = [
    {
        "role": "user",
        "content": [
            {"image": image_path,
            "max_pixels": 1004270,
},
            {"text": prompt}
        ]
    }
]

# Preparation for inference
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)
inputs = inputs.to("cuda")

# Inference: Generation of the output
generated_ids = model.generate(**inputs, max_new_tokens=128)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)

# try:
#     text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
# except Exception as e:
#     print(f"Error during tokenization: {e}")
#     exit()

# try:
#     generated_ids = model.generate(
#         model_inputs.input_ids,
#         attention_mask=model_inputs.attention_mask,
#         max_new_tokens=512,
#         do_sample=False
#     )
#     generated_ids = [
#         output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
#     ]
#     response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
# except Exception as e:
#     print(f"Error during generation: {e}")
#     exit()

# print("--- Model Response ---")
# print(response)