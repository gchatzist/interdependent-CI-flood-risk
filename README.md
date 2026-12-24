# interdependent-CI-flood-risk
This repository contains the code base for the integrated interdepedent infrastructure service disruptions model and flood adaptation measure appraisal framework, developed within the European Union’s Horizon 2020 research and innovation programme entitled ‘ARSINOE’ (grant agreement No. 101037424).

For more details please refer to the corresponding publication: 
G.A. Chatzistefanou, A.S. Chen, S. Djordjevic, L.S. Vamvakeridou-Lyroudia, D.A. Savic, A framework for flood adaptation measure evaluation incorporating interdependent critical infrastructure service disruptions


## Overview
The flood adaptation measure appraisal framework consists of 4 main modules, as shown below. This repository contains the code for modules (b), (c) and (d). Information about the Caflood flood simulation software (step a) can be found [here](https://www.exeter.ac.uk/research/centres/cws/resources/caddies/). 

![overview](img/1_Framework_v2.png)


## Repository contents
- `/main_scripts`: Contains the main scripts for reproducing the analysis
    - `0_CI_networks_generation.py`: Functions for generating the CI networks used for the analysis.
    - `1_networks_analysis.py`: Main functions for the integrated interdependent infrastructure model.
    - `2_damages_analysis.py`: Functions to estimate direct flood damage to buildings using depth-damage curves, and calculate Expected Annual Damage (EAD)
    - `3_annualized_disruption.py`: Functions to estimate the Expected Annual Service Disruption (EASD) index. Requires `1_networks_analysis.py` in the same folder.
    - `4_Paper calcs.py`: Extra functions for calculations.

No case-study data is included. All paths, IDs and coordinates in the scripts are placeholders. Please see 'Virtual testbed data' section below.

## Virtual testbed data
The methodology was demonstrated on a virtual testbed based on a town in the UK. Although in the publication the case study was anonymized, the virtual testbed case study data are not made publicly available to avoid identification of the real location the case study is based on, at the request of local stakeholders to avoid misinterpretation of the results by the public. However, they will be made available upon reasonable and non-commercial requests.

## Citation 
G.A. Chatzistefanou, A.S. Chen, S. Djordjevic, L.S. Vamvakeridou-Lyroudia, D.A. Savic. "A framework for flood adaptation measure evaluation incorporating interdependent critical infrastructure service disruptions" 

## License
The code in this repository is licensed under the MIT License (MIT). See LICENSE.txt <LICENSE.txt>_ for rights and obligations.
