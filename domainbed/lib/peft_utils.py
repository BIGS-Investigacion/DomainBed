from peft import LoraConfig

def set_LoRA_config(hparams):

    lora_config = LoraConfig(
                r=hparams['lora_r'],
                lora_alpha=hparams['lora_alpha'],
                target_modules=hparams['lora_target_modules'],
                bias=hparams['lora_bias'],
                lora_dropout = hparams['lora_dropout']
            )

    return lora_config