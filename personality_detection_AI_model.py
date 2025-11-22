
import pandas as pd
from sklearn.preprocessing import LabelEncoder 
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
a = pd.read_csv(r'C:\Users\sumit\OneDrive\Documents\data.csv')
b = pd.DataFrame(a)
print(b.head(50))
c = LabelEncoder()
b['Gender'] = c.fit_transform(b['Gender'])
b['Personality'] = c.fit_transform(b['Personality'])
b['Interest'] = c.fit_transform(b['Interest'])
print(b.head(50))
inputs = b[['Age','Gender','Education','Introversion Score','Sensing Score','Thinking Score','Judging Score','Interest']]
output = b['Personality']
g = XGBClassifier()
g.fit(inputs,output)
first =  float(input("enter your age=:"))
second = int(input("enter your gender=:"))
third = int(input("input your education=:"))
fourth = float(input("enter yout introvert_score=:"))
fifth = float(input("enter your Sensing Score=:"))
sixth = float(input("enter your  Thinking Score=:"))
nulls = float(input("enter your judging score=:"))
seventh = int(input("enter your intrest=:"))
done = g.predict([[first,second,third,fourth,fifth,sixth,nulls,seventh]])
print(done)
entp_description = """
ENTP (The Debater) — Extroverted, Intuitive, Thinking, Perceiving

ENTPs are energetic, curious, and intellectually driven individuals who thrive on new ideas and challenges.
They love to question everything and enjoy debating just for the fun of exploring different perspectives.
As natural innovators, ENTPs are quick learners who think outside the box and adapt easily to change.

🧠 Strengths:
- Creative problem-solvers who enjoy exploring new concepts
- Quick, logical thinkers who love innovation
- Excellent communicators and debaters
- Confident and independent

⚡ Weaknesses:
- Can get bored with routine or repetition
- Sometimes argue just to challenge others
- May overlook emotional sensitivity in discussions
- Tendency to jump between ideas without finishing them

💼 Best Careers:
- Entrepreneur / Startup Founder
- Software Developer / AI Engineer
- Marketing Strategist or Consultant
- Research Scientist
- Lawyer or Inventor

ENTPs see the world as a playground of possibilities — their minds never stop generating new ideas or ways to improve things.
They are the creative spark in any team, pushing boundaries and inspiring others to think differently.
"""

intp_description = """
INTP (The Thinker / The Architect) — Introverted, Intuitive, Thinking, Perceiving

INTPs are logical, analytical, and independent thinkers who love to understand how things work.
They are curious problem-solvers who enjoy exploring abstract ideas, complex systems, and theories.
INTPs often think deeply before speaking and prefer spending time alone to reflect and analyze.

🧠 Strengths:
- Highly logical and objective
- Excellent at finding patterns and solving abstract problems
- Creative innovators with original ideas
- Independent and self-motivated learners

⚡ Weaknesses:
- Can appear detached or lost in thought
- Struggle with routine or repetitive work
- May overanalyze instead of taking quick action
- Difficulty expressing emotions clearly

💼 Best Careers:
- Data Scientist / Machine Learning Engineer
- Software Developer / Systems Architect
- Research Scientist / Theoretical Physicist
- Philosopher / Mathematician
- AI Researcher or Analyst

INTPs are deep thinkers who constantly ask “Why?” and “How?”
They enjoy experimenting with logic, technology, and new ideas — not for fame, but for understanding.
They are most alive when solving complex puzzles, writing code, or discovering new concepts that change how people think.
"""

esfp_description = """
ESFP (The Performer / The Entertainer) — Extroverted, Sensing, Feeling, Perceiving

ESFPs are energetic, spontaneous, and fun-loving individuals who bring excitement wherever they go.
They live in the moment, love being around people, and have a natural charm that makes them the center of attention.
They value experiences, emotions, and personal connections more than theories or routines.

🧠 Strengths:
- Outgoing, enthusiastic, and optimistic
- Great at connecting with others emotionally
- Adaptable and open to new experiences
- Excellent sense of humor and style
- Encouraging and supportive in social settings

⚡ Weaknesses:
- Can avoid deep or difficult topics
- May struggle with long-term planning
- Dislike strict schedules or complex theories
- Impulsive decision-making at times

💼 Best Careers:
- Performer / Actor / Musician
- Event Manager or Public Relations Specialist
- Marketing or Sales Executive
- Social Media Influencer / Content Creator
- Nurse / Counselor / Hospitality Manager

ESFPs are the heart of social life — they light up any room they enter.
They thrive in environments where they can interact, inspire, and make others smile.
Their optimism and warmth make them natural motivators, leaders, and entertainers.
"""

enfj_description = """
ENFJ (The Protagonist / The Mentor) — Extroverted, Intuitive, Feeling, Judging

ENFJs are natural leaders who inspire and motivate others with their vision, compassion, and charisma.
They are deeply empathetic and thrive on helping people grow, often putting others' needs before their own.
ENFJs are organized, idealistic, and great at turning dreams into reality through teamwork and encouragement.

🧠 Strengths:
- Strong leadership and communication skills
- Deeply empathetic and emotionally intelligent
- Great at motivating and guiding others
- Responsible, loyal, and dependable
- Skilled at seeing potential in people

⚡ Weaknesses:
- Can be overly selfless or take on too much responsibility
- Sensitive to criticism or conflict
- May struggle to say no or set personal boundaries
- Sometimes idealize people or situations

💼 Best Careers:
- Teacher / Professor / Mentor
- Psychologist / Counselor / Therapist
- Human Resource Manager
- Community Leader / Public Speaker
- Project Manager / Social Worker

ENFJs are visionaries who bring out the best in people.
They have a rare combination of empathy, intelligence, and leadership that allows them to guide others toward positive change.
Driven by purpose, ENFJs believe in a better world — and work tirelessly to make it happen.
"""

isfp_description = """
ISFP (The Artist / The Adventurer) — Introverted, Sensing, Feeling, Perceiving

ISFPs are gentle, creative, and open-minded individuals who value freedom, beauty, and authenticity.
They prefer to live in the present moment and enjoy exploring life through hands-on experiences, art, and nature.
ISFPs often express themselves through creativity rather than words — they show who they are by what they do.

🧠 Strengths:
- Artistic, sensitive, and imaginative
- Calm and adaptable under pressure
- Deeply empathetic and caring
- Honest and loyal to their values
- Appreciate small details and sensory beauty

⚡ Weaknesses:
- Can be private or hard to get to know
- May avoid confrontation or difficult decisions
- Sometimes struggle with long-term planning
- Easily hurt by criticism

💼 Best Careers:
- Artist / Designer / Photographer
- Musician / Performer / Writer
- Fashion or Interior Designer
- Nurse / Therapist / Counselor
- Environmentalist / Animal Care Specialist

ISFPs are quiet adventurers who seek meaning through creativity and personal experience.
They find joy in simple moments — painting, music, helping others, or being in nature.
Their gentle presence and artistic soul often inspire others to slow down and appreciate life’s beauty.
"""

isfj_description = """
ISFJ (The Defender / The Nurturer) — Introverted, Sensing, Feeling, Judging

ISFJs are warm, reliable, and deeply caring individuals who find purpose in helping others.
They are practical protectors who quietly make the world a better place through kindness, responsibility, and loyalty.
ISFJs notice the little things — details others often miss — and use them to create comfort and stability for those they love.

🧠 Strengths:
- Kind, thoughtful, and supportive
- Detail-oriented and highly dependable
- Great memory and organizational skills
- Strong sense of duty and responsibility
- Loyal and dedicated to people they care about

⚡ Weaknesses:
- May struggle to say no or set boundaries
- Can take criticism too personally
- Often neglect their own needs
- Resistant to sudden change or chaos

💼 Best Careers:
- Nurse / Healthcare Worker
- Teacher / Mentor / Counselor
- Social Worker / Human Resources
- Administrator / Project Coordinator
- Librarian / Archivist / Office Manager

ISFJs are the quiet guardians of kindness — dependable people who care deeply about the happiness and security of others.
They find meaning in helping, healing, and maintaining harmony, and their gentle strength holds communities together.
Their actions may be quiet, but their impact is lasting and powerful.
"""

estj_description = """
ESTJ (The Executive / The Organizer) — Extroverted, Sensing, Thinking, Judging

ESTJs are natural organizers, leaders, and decision-makers who value structure, order, and responsibility.
They are practical, confident, and hardworking individuals who believe in doing things the right way — efficiently and effectively.
ESTJs thrive in leadership roles and often take charge to make sure goals are met and standards are maintained.

🧠 Strengths:
- Excellent leadership and management skills
- Strong sense of duty and reliability
- Clear, logical, and decisive thinkers
- Great at organizing people and systems
- Hardworking, disciplined, and goal-oriented

⚡ Weaknesses:
- Can be inflexible or overly controlling
- May struggle to accept unconventional ideas
- Sometimes too focused on rules and traditions
- Can overlook emotional or creative perspectives

💼 Best Careers:
- Business Manager / Executive / Entrepreneur
- Military Officer / Law Enforcement
- Project Manager / Operations Director
- Banker / Financial Analyst / Accountant
- School Principal / Administrator

ESTJs are the backbone of organizations — practical, efficient, and confident in their decisions.
They lead by example and inspire others through discipline and consistency.
With their drive for order and results, ESTJs turn plans into achievements and vision into reality.
"""

infp_description = """
INFP (The Mediator / The Idealist) — Introverted, Intuitive, Feeling, Perceiving

INFPs are compassionate dreamers and deep thinkers who seek meaning, authenticity, and emotional connection in everything they do.
They are guided by their values and imagination, often striving to make the world a kinder and more beautiful place.
INFPs may seem quiet on the outside, but their inner world is rich with creativity, empathy, and idealism.

🧠 Strengths:
- Deeply empathetic and emotionally aware
- Creative and imaginative thinkers
- Loyal to their values and loved ones
- Strong sense of purpose and morality
- Skilled at understanding people’s emotions

⚡ Weaknesses:
- Can be overly idealistic or perfectionistic
- Struggle with practical or routine tasks
- May avoid confrontation or conflict
- Easily discouraged by criticism or harsh realities

💼 Best Careers:
- Writer / Poet / Artist / Designer
- Psychologist / Counselor / Therapist
- Teacher / Professor / Humanitarian Worker
- Social Media Creator / Content Writer
- Musician / Film Producer / Game Designer

INFPs are gentle souls who see the world not as it is, but as it could be.
They thrive when expressing their creativity and helping others find hope or meaning.
Driven by empathy and imagination, they quietly shape the world through kindness and inspiration.
"""

infp_description = """
INFP (The Mediator / The Idealist) — Introverted, Intuitive, Feeling, Perceiving

INFPs are compassionate dreamers and deep thinkers who seek meaning, authenticity, and emotional connection in everything they do.
They are guided by their values and imagination, often striving to make the world a kinder and more beautiful place.
INFPs may seem quiet on the outside, but their inner world is rich with creativity, empathy, and idealism.

🧠 Strengths:
- Deeply empathetic and emotionally aware
- Creative and imaginative thinkers
- Loyal to their values and loved ones
- Strong sense of purpose and morality
- Skilled at understanding people’s emotions

⚡ Weaknesses:
- Can be overly idealistic or perfectionistic
- Struggle with practical or routine tasks
- May avoid confrontation or conflict
- Easily discouraged by criticism or harsh realities

💼 Best Careers:
- Writer / Poet / Artist / Designer
- Psychologist / Counselor / Therapist
- Teacher / Professor / Humanitarian Worker
- Social Media Creator / Content Writer
- Musician / Film Producer / Game Designer

INFPs are gentle souls who see the world not as it is, but as it could be.
They thrive when expressing their creativity and helping others find hope or meaning.
Driven by empathy and imagination, they quietly shape the world through kindness and inspiration.
"""


enfp_description = """
ENFP (The Campaigner / The Inspirer) — Extroverted, Intuitive, Feeling, Perceiving

ENFPs are enthusiastic, creative, and free-spirited individuals who see life as a world full of possibilities.
They are passionate about ideas, people, and experiences — always searching for meaning and inspiration in everything they do.
ENFPs are natural motivators who uplift others with their optimism, imagination, and genuine warmth.

🧠 Strengths:
- Highly creative and full of new ideas
- Excellent communicators and motivators
- Deeply empathetic and emotionally aware
- Open-minded, curious, and adaptable
- Energetic and inspiring to others

⚡ Weaknesses:
- Can struggle to stay focused on one goal
- May overthink or get emotionally overwhelmed
- Dislike strict schedules or routines
- Can be overly idealistic or disorganized

💼 Best Careers:
- Writer / Journalist / Content Creator
- Marketing / Branding / Public Relations
- Counselor / Psychologist / Teacher
- Actor / Filmmaker / Creative Director
- Entrepreneur / Innovator / AI Product Designer

ENFPs are visionaries who light up every room they enter.
They believe in people’s potential and love helping others discover their passions.
With their enthusiasm and creativity, ENFPs turn inspiration into action and dreams into movements.
"""
intj_description = """
INTJ (The Mastermind / The Strategist) — Introverted, Intuitive, Thinking, Judging

INTJs are analytical, independent, and visionary thinkers who love mastering complex ideas and turning them into effective strategies.
They value intelligence, logic, and efficiency, often striving for perfection in everything they do.
INTJs are future-oriented planners who see patterns others miss and create long-term systems to achieve their goals.

🧠 Strengths:
- Strategic and long-term thinkers
- Extremely independent and self-confident
- Logical, organized, and highly focused
- Excellent problem-solvers and planners
- Driven by growth, efficiency, and knowledge

⚡ Weaknesses:
- Can appear distant or overly critical
- May struggle with emotions or small talk
- Perfectionistic tendencies can cause stress
- Sometimes underestimate the importance of teamwork

💼 Best Careers:
- Data Scientist / Machine Learning Engineer
- Software Architect / Systems Designer
- Research Scientist / Analyst
- CEO / Project Manager / Consultant
- Engineer / Mathematician / Economist

INTJs are the architects of ideas — logical planners who turn abstract concepts into real-world innovations.
They are motivated by mastery, knowledge, and achievement, preferring results over recognition.
When INTJs set their vision, they pursue it relentlessly until it becomes reality.
"""

esfj_description = """
ESFJ (The Caregiver / The Consul) — Extroverted, Sensing, Feeling, Judging

ESFJs are warm, loyal, and outgoing individuals who love creating harmony and bringing people together.
They are deeply caring and dependable, always ready to help and support those around them.
ESFJs take pride in their sense of duty and are happiest when everyone around them feels valued, comfortable, and cared for.

🧠 Strengths:
- Empathetic, nurturing, and kind-hearted
- Responsible and highly organized
- Great at teamwork and communication
- Loyal, supportive, and dependable
- Create harmony and positivity wherever they go

⚡ Weaknesses:
- Can be overly self-sacrificing or people-pleasing
- Sensitive to criticism or conflict
- May focus too much on social approval
- Dislike sudden change or unpredictability

💼 Best Careers:
- Teacher / Counselor / Nurse
- Human Resources / Manager / Administrator
- Customer Service / Event Planning / Public Relations
- Hospitality / Community Organizer / Therapist
- Healthcare Professional / Educator

ESFJs are the heart of every community — compassionate, loyal, and committed to making others feel seen and appreciated.
They find purpose in nurturing relationships, building stability, and creating a positive environment for everyone.
Their kindness, responsibility, and optimism make them invaluable both personally and professionally.
"""




if done == 3:
    print(entp_description)
else:
    pass
if done == 11:
    print(intp_description)
else:
    pass
if done == 5:
    print(esfp_description)
else:
    pass
if done == 0:
    print(enfj_description)
else:
    pass
if done == 13:
    print(isfp_description)
else:
    pass
if done == 12:
    print(isfj_description)
else:
    pass
if done ==  6:
    print(estj_description)
else:
    pass
if done == 9:
    print(infp_description)
else:
    pass
if done == 7:
    print(esfp_description)
else:
    pass
if done == 1:
    print(enfp_description)
else:
    pass
if done == 10:
    print(intj_description)
else:
    pass

if done ==  4:
    print(esfj_description)
else:
    pass