# 03 Hoisted hold

Holds each robot in the air with an external force (like a crane; the robot is
never in free fall, so the arms feel full gravity). With zero policy output the
legs and waist must stay within 3° of the default pose. With both hands straight
out in front, the shoulder pitch sag is printed and checked: about 9° with empty
hands and about 16° holding 2 kg in each hand (limits 13° and 22°, since kp and
link masses are randomized).
